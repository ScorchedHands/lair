using Lair.Backends.Cpu;
using Lair.Kv;
using Lair.Loader;
using Lair.Models.Engine;
using Lair.Models.Scheduling;
using Lair.Sampling;
using Lair.Sampling.Drafting;

namespace Lair.Tests;

/// <summary>
/// CPU-only gates on the batched draft-verify seam: one bounded single-forward window put against the sequential accept-prefix path and against an
/// undrafted greedy run of the same model and sampling posture. A drafted boundary's token stream, its accepted prefix length under ragged windows and
/// rejections, its reject-everything and empty-window postures, and every accept-rate tally must come out identical to what one-forward-per-token
/// verification produced — including seeded sampling, where the RNG draw order is part of the claim. The served sequence's bytes are compared too: a
/// rejected draft may not extend a sequence or leave a byte an undrafted run would not have written, and the scratch storage a window runs against must
/// hand its own blocks back when the boundary ends. A window wider than this engine can carry in one sub-batch is refused naming its ceiling without
/// touching the sequence. Runs in the serialized real-model lane with the other serve suites; no CUDA participation.
/// </summary>
[Trait("Category", "Mtp")]
[Collection("model-loaded")] // shares one serialized lane with the other real-model suites: two engines mapping 270 MB at once is not what this box should be doing
public sealed class MtpBatchedVerifyTests
{
    private const int PromptTokens = 16;

    /// <summary>An id no vocabulary can produce, so fixture runs finish on their generation ceiling rather than a tokenizer stop token.</summary>
    private static readonly int NeverEos = -1;

    // A fixed out-of-continuation token: it cannot be what the model samples at any position of the recorded stream under the same posture, so heads
    // proposing it are provably wrong exactly where they propose.
    private static int ForbiddenIdIn(IReadOnlyList<int> continuation) => ContinuationIds(continuation).Contains(0) ? 1 : 0;

    private static HashSet<int> ContinuationIds(IReadOnlyList<int> continuation) => [.. continuation];

    // ---------------------------------------------------------------- batched window equals the sequential accept-prefix path, token for token and byte for byte

    [Theory]
    [InlineData(0f, 4)]       // greedy posture, one window of four drafts per boundary
    [InlineData(0.7f, 3)]     // seeded sampling posture (seed fixed below), window of three — the RNG draw order is part of what must match
    public void BatchedWindow_OracleHead_MatchesSequentialVerifyAndUndraftedStream(float temperature, int draftWindow)
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        SamplingParams sampling = new() { Temperature = temperature, TopK = 40, TopP = 1.0f, Seed = 20261129 };
        const int ceiling = 8;

        using CpuBackend backend = new();
        using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
        using BlockPool pool = NewPool(model, backend);

        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        List<int> baseline;
        float[] baselineKv;
        long undraftedAppendsSeen;
        using (IKvSequence kv = pool.NewSequence())
        {
            _ = model.Prefill(prompt, kv);
            baseline = UndraftedRun(model, kv, prompt, sampling, ceiling);
            undraftedAppendsSeen = kv.Length - PromptTokens; // Prefill wrote the prompt positions; each decode step fed one token more
            baselineKv = ReadKv(model, kv);
        }

        Assert.Equal(ceiling, baseline.Count); // a deterministic fixture stream fills its ceiling before any sentinel stop id here

        using IKvSequence sequentialKv = pool.NewSequence();
        DraftedRunResult sequential = RunSequentialArm(model, sequentialKv, prompt, sampling, OracleHead(baseline, draftWindow, PromptTokens), ceiling);

        using IKvSequence batchedKv = pool.NewSequence();
        BatchedVerifyOutcome batched = RunBatchedArm(model, pool, batchedKv, prompt, sampling, OracleHead(baseline, draftWindow, PromptTokens), ceiling);

        Assert.Equal(FinishReason.Length, batched.Run.Reason); // the scripted continuation never emits the sentinel stop id
        Assert.Equal(baseline, sequential.Tokens);
        Assert.Equal(baseline, batched.Run.Tokens); // one window forward per boundary produced exactly the undrafted token stream

        Assert.Equal(undraftedAppendsSeen + PromptTokens, sequentialKv.Length);
        Assert.Equal(sequentialKv.Length, batchedKv.Length); // same appended positions as both references: drafts added nothing extra anywhere
        Assert.Equal(baselineKv, ReadKv(model, batchedKv)); // every committed byte is what the undrafted run wrote at that position and layer

        Assert.Equal(sequential.Tallies, batched.Run.Tallies); // proposed/accepted/rejected/mismatch/full-accept tallies are posture-for-posture identical
        Assert.True(batched.Run.Tallies.AcceptRate > 0.999);

        // The seam spent exactly one window forward per boundary it advanced, and every boundary carried the whole clamped window in that single sub-batch.
        Assert.Equal(sequential.Tallies.StepsAdvanced, batched.WindowForwards);
        Assert.Equal(ExpectedWindowedProposalCount(ceiling - 1, draftWindow), sequential.Tallies.DraftsProposed); // oracle head: nothing rejected anywhere
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void BatchedWindow_AlwaysWrongHead_RejectsEverything_AndOutputAndKvStayIdenticalToUndrafted(int draftWindow)
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        SamplingParams sampling = new() { Temperature = 0f };
        const int ceiling = 6;

        using CpuBackend backend = new();
        using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
        using BlockPool pool = NewPool(model, backend);

        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        List<int> baseline;
        float[] baselineKv;
        long undraftedAppendsSeen;
        using (IKvSequence kv = pool.NewSequence())
        {
            _ = model.Prefill(prompt, kv);
            baseline = UndraftedRun(model, kv, prompt, sampling, ceiling);
            undraftedAppendsSeen = kv.Length - PromptTokens;
            baselineKv = ReadKv(model, kv);
        }

        // Adversarial head: a provably out-of-continuation id at every position. Acceptance dies at each boundary's first proposal, whose target sample is
        // still authoritative output — the stream stays identical while nothing extra reaches KV on either verify posture.
        using IKvSequence sequentialKv = pool.NewSequence();
        DraftedRunResult sequential = RunSequentialArm(model, sequentialKv, prompt, sampling, WrongHead(baseline, draftWindow, PromptTokens), ceiling);

        using IKvSequence batchedKv = pool.NewSequence();
        BatchedVerifyOutcome batched = RunBatchedArm(model, pool, batchedKv, prompt, sampling, WrongHead(baseline, draftWindow, PromptTokens), ceiling);

        Assert.Equal(baseline, sequential.Tokens);
        Assert.Equal(baseline, batched.Run.Tokens); // rejected drafts changed no token of the output stream on either arm
        Assert.Equal(undraftedAppendsSeen + PromptTokens, batchedKv.Length); // identical append footprint to the undrafted reference
        Assert.Equal(baselineKv, ReadKv(model, batchedKv)); // every speculative row this window computed stayed out of the served cache

        Assert.Equal(sequential.Tallies, batched.Run.Tallies);
        Assert.Equal(ceiling - 1, batched.Run.Tallies.DraftsProposed); // consultation stops at each boundary's first mismatch regardless of window size
        Assert.Equal(0, batched.Run.Tallies.DraftTokensAccepted);
        Assert.Equal(0.0, batched.Run.Tallies.AcceptRate);
        Assert.Equal(ceiling - 1, batched.Run.Tallies.MismatchedSteps);

        // Each boundary consulted one row of its window and committed exactly that row: the pending token's own position, nothing speculative.
        Assert.Equal(ceiling - 1, batched.WindowForwards);
    }

    [Fact]
    public void BatchedWindow_MixedHead_AcceptsPrefixRejectsTail_PreservesAcceptedPrefixLengthAndTallies()
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        SamplingParams sampling = new() { Temperature = 0f };
        const int ceiling = 6;

        using CpuBackend backend = new();
        using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
        using BlockPool pool = NewPool(model, backend);

        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        List<int> baseline;
        float[] baselineKv;
        using (IKvSequence kv = pool.NewSequence())
        {
            _ = model.Prefill(prompt, kv);
            baseline = UndraftedRun(model, kv, prompt, sampling, ceiling);
            baselineKv = ReadKv(model, kv);
        }

        // Mixed head: matches the reference for one position per boundary, then proposes a provably wrong token — acceptance takes the prefix and rejects
        // exactly that tail on every boundary, including the final clamped window.
        using IKvSequence sequentialKv = pool.NewSequence();
        DraftedRunResult sequential = RunSequentialArm(model, sequentialKv, prompt, sampling, PrefixThenWrongHead(baseline, PromptTokens), ceiling);

        using IKvSequence batchedKv = pool.NewSequence();
        BatchedVerifyOutcome batched = RunBatchedArm(model, pool, batchedKv, prompt, sampling, PrefixThenWrongHead(baseline, PromptTokens), ceiling);

        Assert.Equal(baseline, sequential.Tokens);
        Assert.Equal(baseline, batched.Run.Tokens); // the accepted prefix plus each mismatch position's own target sample is exactly the reference stream
        Assert.Equal(PromptTokens + baseline.Count - 1, batchedKv.Length); // one append per fed token — like the undrafted run, where the last sampled token stays pending and unforwarded
        Assert.Equal(baselineKv, ReadKv(model, batchedKv));

        // Boundary trace for a window of two against six generated tokens: [match,reject] consumes two steps twice, then the final boundary's clamped single
        // proposal still records as accepted even though this very token finishes the ceiling. Consultation stops at each mismatch, so rejected tails past
        // index 1 never count — identical on both arms.
        Assert.Equal(5, batched.Run.Tallies.DraftsProposed); // 2 + 2 + 1 (clamped tail window)
        Assert.Equal(3, batched.Run.Tallies.DraftTokensAccepted); // the accepted prefix of each boundary: match at index 0 twice plus the clamped single-match tail
        Assert.Equal(0.6, batched.Run.Tallies.AcceptRate);
        Assert.Equal(2, batched.Run.Tallies.MismatchedSteps); // only the two full-window boundaries reached a rejection position
        Assert.Equal(1, batched.Run.Tallies.FullyAcceptedSteps); // the clamped boundary consumed its whole (single-proposal) window by accepting it

        Assert.Equal(sequential.Tallies, batched.Run.Tallies);
    }

    [Fact]
    public void BatchedWindow_EmptyWindowHead_AdvancesExactlyOneRowPerBoundary()
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        SamplingParams sampling = new() { Temperature = 0f };
        const int ceiling = 5;

        using CpuBackend backend = new();
        using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
        using BlockPool pool = NewBlockPool(model, backend, capacityBlocks: 64);

        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        List<int> baseline;
        using (IKvSequence kv = pool.NewSequence())
        {
            _ = model.Prefill(prompt, kv);
            baseline = UndraftedRun(model, kv, prompt, sampling, ceiling);
        }

        // A head that proposes nothing turns every boundary into one ordinary decode step on either arm: output stays identical and the tallies say so.
        using IKvSequence sequentialKv = pool.NewSequence();
        DraftedRunResult sequential = RunSequentialArm(model, sequentialKv, prompt, sampling, EmptyHead(), ceiling);

        using IKvSequence batchedKv = pool.NewSequence();
        BatchedVerifyOutcome batched = RunBatchedArm(model, pool, batchedKv, prompt, sampling, EmptyHead(), ceiling);

        Assert.Equal(baseline, sequential.Tokens);
        Assert.Equal(baseline, batched.Run.Tokens);
        Assert.Equal(0, batched.Run.Tallies.DraftsProposed);
        Assert.Equal(0.0, batched.Run.Tallies.AcceptRate);
        Assert.Equal(ceiling - 1, batched.Run.Tallies.NoProposalSteps); // the first token came from prefill logits; each later boundary advanced one ordinary step
        Assert.Equal(ceiling - 1, batched.Run.Tallies.StepsAdvanced);

        Assert.Equal(sequential.Tallies, batched.Run.Tallies);
        Assert.Equal(ceiling - 1, batched.WindowForwards); // an empty window is still exactly one row carried by one forward
    }

    [Fact]
    public void BatchedWindow_RaggedClampedWindows_PreserveAcceptedPrefixLengthPerBoundary()
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        SamplingParams sampling = new() { Temperature = 0f };
        const int ceiling = 7;
        const int window = 3;

        using CpuBackend backend = new();
        using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
        using BlockPool pool = NewBlockPool(model, backend, capacityBlocks: 64);

        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        List<int> baseline;
        float[] baselineKv;
        using (IKvSequence kv = pool.NewSequence())
        {
            _ = model.Prefill(prompt, kv);
            baseline = UndraftedRun(model, kv, prompt, sampling, ceiling);
            baselineKv = ReadKv(model, kv);
        }

        // Oracle head with a window of three against seven generated tokens: full windows while budget allows, then the truncated tail — each boundary's
        // accepted prefix length and per-boundary emitted count must match the sequential arm exactly.
        SpeculativeDecoder decoder = new(sampling, OracleHead(baseline, window, PromptTokens), model.Desc.VocabSize);
        using IKvSequence sequentialKv = pool.NewSequence();
        _ = model.Prefill(prompt, sequentialKv);
        int? firstSequential = decoder.StartFromLogits(model.LastLogits(), prompt, NeverEos) ?? throw new InvalidOperationException("fixture stream must not end at the sentinel id");

        List<IReadOnlyList<int>> sequentialEmitted = [];
        while (true)
        {
            DraftedAdvance step = decoder.Advance((token, seq) => model.DecodeNext(token, seq), sequentialKv, prompt, generationTokenCeiling: ceiling, eosId: NeverEos);
            sequentialEmitted.Add(step.EmittedTokens);
            if (step.Finished is not null)
            {
                break;
            }
        }

        BatchedDraftVerifier verifier = new(sampling, OracleHead(baseline, window, PromptTokens), model, pool);
        using IKvSequence batchedKv = pool.NewSequence();
        _ = model.Prefill(prompt, batchedKv);
        int? firstBatched = verifier.StartFromLogits(model.LastLogits(), prompt, NeverEos) ?? throw new InvalidOperationException("fixture stream must not end at the sentinel id");

        List<IReadOnlyList<int>> batchedEmitted = [];
        while (true)
        {
            DraftedAdvance step = verifier.Advance(batchedKv, prompt, generationTokenCeiling: ceiling, eosId: NeverEos);
            batchedEmitted.Add(step.EmittedTokens);

            // Mid-run posture fact for the ragged tail: a boundary that consumed its whole clamped window committed exactly one position per fed row,
            // never a speculative one — sequence length tracks accepted feeds at every step of the run.
            Assert.Equal(PromptTokens + verifier.Generated.Count - 1, batchedKv.Length);

            if (step.Finished is not null)
            {
                break;
            }
        }

        Assert.Equal(firstSequential, firstBatched);
        Assert.Equal(sequentialEmitted.Count, batchedEmitted.Count); // same boundary grouping: a fully consumed window ends a boundary on both arms
        for (int i = 0; i < sequentialEmitted.Count; i++)
        {
            Assert.Equal(sequentialEmitted[i], batchedEmitted[i]); // per-boundary accepted prefix lengths match position by position
        }

        Assert.Equal(baseline, [.. decoder.Generated]); // window grouping changed no token of the sequential arm's stream
        Assert.Equal(baseline, [.. verifier.Generated]); // and none of the batched arm's either
        Assert.Equal(decoder.Tallies.Snapshot(), verifier.Tallies.Snapshot());
        Assert.Equal(PromptTokens + baseline.Count - 1, batchedKv.Length);
        Assert.Equal(baselineKv, ReadKv(model, batchedKv));
    }

    // ---------------------------------------------------------------- rejected-draft safety and scratch block discipline

    [Fact]
    public void BatchedVerify_RejectedDrafts_ExtendNothing_AndScratchReturnsEveryBlockItTook()
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        SamplingParams sampling = new() { Temperature = 0f };
        const int ceiling = 6;
        const int window = 4;

        using CpuBackend backend = new();
        using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
        using BlockPool pool = NewBlockPool(model, backend, capacityBlocks: 64);

        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        List<int> baseline;
        float[] baselineKv;
        long undraftedAppendsSeen;
        using (IKvSequence kv = pool.NewSequence())
        {
            _ = model.Prefill(prompt, kv);
            baseline = UndraftedRun(model, kv, prompt, sampling, ceiling);
            undraftedAppendsSeen = kv.Length - PromptTokens;
            baselineKv = ReadKv(model, kv);
        }

        int usedBeforeDrafting = pool.UsedBlocks; // the reference run's own sequence is released here: drafting starts from a known block footprint

        BatchedDraftVerifier verifier = new(sampling, WrongHead(baseline, window, PromptTokens), model, pool);
        using IKvSequence draftedKv = pool.NewSequence();

        _ = model.Prefill(prompt, draftedKv);
        int promptPositions = draftedKv.Length;
        Assert.Equal(PromptTokens, promptPositions);

        // The run starts the way a served pipeline does: its first generated token comes from the prompt window's logits row, with no forward behind it.
        _ = verifier.StartFromLogits(model.LastLogits(), prompt, NeverEos) ?? throw new InvalidOperationException("fixture stream must not end at the sentinel id");

        // One boundary with a four-row window against an always-wrong head: the window computed three speculative rows and committed none of them — only
        // the pending token's own position reaches the served sequence.
        DraftedAdvance first = verifier.Advance(draftedKv, prompt, generationTokenCeiling: ceiling, eosId: NeverEos);

        Assert.Equal(0, first.Draft.AcceptedCount); // every proposal of this window mismatched at index 0 and ended acceptance there
        Assert.Equal(1, first.Draft.ProposedCount); // consultation stopped at the mismatch, so only that position was consulted
        Assert.False(first.Draft.FullyAccepted);
        Assert.Equal(promptPositions + 1, draftedKv.Length); // exactly the fed row; every rejected draft's speculative row stayed in scratch and left with it

        List<int> stream = [.. first.EmittedTokens];
        while (true)
        {
            DraftedAdvance step = verifier.Advance(draftedKv, prompt, generationTokenCeiling: ceiling, eosId: NeverEos);
            stream.AddRange(step.EmittedTokens);
            if (step.Finished is not null)
            {
                break;
            }
        }

        Assert.Equal(baseline.Skip(1).ToList(), stream); // the whole continuation after the prefill-sampled first token matches the undrafted run exactly
        Assert.Equal(undraftedAppendsSeen + PromptTokens, draftedKv.Length);
        Assert.Equal(baselineKv, ReadKv(model, draftedKv));

        Assert.True(verifier.WindowForwards >= 1); // every boundary of this run spent one window forward against scratch storage
        Assert.Equal(0, verifier.Tallies.DraftTokensAccepted);
        Assert.Equal(ceiling - 1, verifier.Tallies.MismatchedSteps);

        // Scratch block discipline while the drafted sequence is still alive: the pool holds exactly the blocks that sequence's own positions need, so every
        // scratch sequence this run opened handed its adopted references and private blocks back at its boundary.
        Assert.Equal(usedBeforeDrafting + (draftedKv.Length + pool.BlockTokens - 1) / pool.BlockTokens, pool.UsedBlocks);

        draftedKv.Dispose();

        // And with the drafted sequence released too, the pool is exactly as it was before drafting started — nothing leaked on either side.
        Assert.Equal(usedBeforeDrafting, pool.UsedBlocks);
    }

    [Fact]
    public void BatchedVerify_WindowWiderThanEngineCeiling_RefusesWithoutTouchingSequenceOrTallies()
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        SamplingParams sampling = new() { Temperature = 0f };

        using CpuBackend backend = new();
        using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
        using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
        using BlockPool pool = NewBlockPool(model, backend, capacityBlocks: 64);

        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        // A head whose cap outruns what one sub-batch can carry: the seam refuses naming its ceiling rather than splitting a window across forwards or
        // running some other posture behind it.
        int rowsNeeded = model.MaxDraftVerifyRows + 1;
        ScriptedDraftHead wideHead = new(rowsNeeded, ctx =>
        {
            List<int> drafts = [];
            for (int i = 0; i < rowsNeeded; i++)
            {
                drafts.Add(1 + i % (ctx.VocabSize - 1)); // in-vocabulary ids: the refusal is about window width, not proposal validity
            }

            return drafts;
        });

        BatchedDraftVerifier verifier = new(sampling, wideHead, model, pool);
        using IKvSequence kv = pool.NewSequence();

        _ = model.Prefill(prompt, kv);
        Assert.NotNull(verifier.StartFromLogits(model.LastLogits(), prompt, NeverEos));

        int lengthBefore = kv.Length;
        MtpTallySnapshot talliesBefore = verifier.Tallies.Snapshot();

        InvalidOperationException error = Assert.Throws<InvalidOperationException>(
            () => verifier.Advance(kv, prompt, generationTokenCeiling: 4096, eosId: NeverEos));

        Assert.Contains("verify ceiling", error.Message);
        Assert.Equal(lengthBefore, kv.Length); // a refused window appended nothing to the served sequence
        Assert.Equal(talliesBefore, verifier.Tallies.Snapshot()); // and it recorded no boundary anywhere
    }

    // ---------------------------------------------------------------- thread posture determinism across arms

    [Fact]
    public void BatchedVerify_GreedyStreamAndTallies_AreIdenticalAcrossThreadQuotas()
    {
        if (ModelFixture.Resolve() is null)
        {
            return; // real-model tests skip when the fixture is absent
        }

        const int ceiling = 6;
        const int window = 4;
        int[] prompt = [.. Enumerable.Repeat(7, PromptTokens)];

        (List<int> Tokens, MtpTallySnapshot Tallies) RunAtThreads(int threads)
        {
            using CpuBackend backend = new(threads: threads, allowAvx2: true);
            using GgufFile gguf = GgufFile.Open(ModelFixture.Resolve()!);
            using TransformerModel model = TransformerModel.Open(gguf, backend, maxContextTokens: 128);
            using BlockPool pool = NewBlockPool(model, backend, capacityBlocks: 64);

            List<int> baseline;
            using (IKvSequence kv = pool.NewSequence())
            {
                _ = model.Prefill(prompt, kv);
                baseline = UndraftedRun(model, kv, prompt, new SamplingParams { Temperature = 0f }, ceiling);
            }

            BatchedDraftVerifier verifier = new(new SamplingParams { Temperature = 0f }, OracleHead(baseline, window, PromptTokens), model, pool);
            using IKvSequence draftedKv = pool.NewSequence();

            DraftedRunResult run = verifier.RunDrafted(
                () =>
                {
                    _ = model.Prefill(prompt, draftedKv);
                    return model.LastLogits();
                },
                draftedKv,
                prompt,
                generationTokenCeiling: ceiling,
                eosId: NeverEos);

            Assert.Equal(baseline, run.Tokens); // greedy drafting reproduces the undrafted stream at this thread quota too
            return ([.. run.Tokens], run.Tallies);
        }

        (List<int> tokens1, MtpTallySnapshot tallies1) = RunAtThreads(1);
        (List<int> tokens4, MtpTallySnapshot tallies4) = RunAtThreads(4);

        Assert.Equal(tokens1, tokens4); // batched verification is deterministic across thread quotas: same kernels, same rows, same decisions
        Assert.Equal(tallies1, tallies4);
    }

    // ---------------------------------------------------------------- helpers

    private static BlockPool NewPool(TransformerModel model, CpuBackend backend) =>
        new(blockTokens: 8, layerCount: model.Desc.LayerCount, kvHeads: model.Desc.KvHeadCount, headDim: model.Desc.HeadDim, capacityBlocks: 96, backend);

    private static BlockPool NewBlockPool(TransformerModel model, CpuBackend backend, int capacityBlocks) =>
        new(blockTokens: 8, layerCount: model.Desc.LayerCount, kvHeads: model.Desc.KvHeadCount, headDim: model.Desc.HeadDim, capacityBlocks, backend);

    // The undrafted reference through the engine's own decode seam: prefill's logits row samples the first token without a forward, then DecodeNext
    // advances one authoritative token per step — greedy or seeded via this run's own Sampler.
    private static List<int> UndraftedRun(TransformerModel model, IKvSequence kv, int[] prompt, SamplingParams sampling, int ceiling)
    {
        Sampler sampler = new(sampling);
        List<int> generated = [];

        Span<float> logits = model.LastLogits();
        int first = sampler.Sample(logits);
        generated.Add(first); // the sentinel id cannot appear in a real vocabulary, so the first sample is always generated
        int pending = first;
        while (generated.Count < ceiling)
        {
            logits = model.DecodeNext(pending, kv);
            int next = sampler.Sample(logits);
            if (next == NeverEos)
            {
                break;
            }

            generated.Add(next);
            pending = next;
        }

        return generated;
    }

    private static DraftedRunResult RunSequentialArm(TransformerModel model, IKvSequence kv, int[] prompt, SamplingParams sampling, IDraftHead head, int ceiling)
    {
        SpeculativeDecoder decoder = new(sampling, head, model.Desc.VocabSize);
        return decoder.RunDrafted(
            (token, seq) => model.DecodeNext(token, seq),
            () =>
            {
                _ = model.Prefill(prompt, kv);
                return model.LastLogits();
            },
            kv,
            prompt,
            generationTokenCeiling: ceiling,
            eosId: NeverEos);
    }

    private static BatchedVerifyOutcome RunBatchedArm(TransformerModel model, IKvPool pool, IKvSequence kv, int[] prompt, SamplingParams sampling, IDraftHead head, int ceiling)
    {
        BatchedDraftVerifier verifier = new(sampling, head, model, pool);
        DraftedRunResult run = verifier.RunDrafted(
            () =>
            {
                _ = model.Prefill(prompt, kv);
                return model.LastLogits();
            },
            kv,
            prompt,
            generationTokenCeiling: ceiling,
            eosId: NeverEos);

        return new BatchedVerifyOutcome(run, verifier.WindowForwards);
    }

    // Every committed K/V region of a sequence, layer by layer and position by position — the byte-level view both arms and the undrafted reference are
    // compared on. Reads go through the pool's own token views, so what is compared is exactly what an attention pass would read back.
    private static float[] ReadKv(TransformerModel model, IKvSequence kv)
    {
        // The byte-level comparison reads through the concrete sequence type this engine's forwards write into — the same views its attention kernels walk.
        SequenceKv sequence = (SequenceKv)kv;

        List<float> values = [];

        for (int layer = 0; layer < model.Desc.LayerCount; layer++)
        {
            for (int pos = 0; pos < sequence.Length; pos++)
            {
                ReadOnlySpan<float> k = sequence.ReadK(pos, layer);
                ReadOnlySpan<float> v = sequence.ReadV(pos, layer);

                if (!k.IsEmpty)
                {
                    values.AddRange(k.ToArray());
                }

                if (!v.IsEmpty)
                {
                    values.AddRange(v.ToArray());
                }
            }
        }

        return [.. values];
    }

    private readonly record struct BatchedVerifyOutcome(DraftedRunResult Run, long WindowForwards);

    // A head that replays the reference continuation from the history it is given: proposals equal what a non-drafted run would sample next at each
    // position, so acceptance covers whole windows. Heads see prompt + accepted tokens only, exactly like real drafting sees its sequence state.
    private static ScriptedDraftHead OracleHead(IReadOnlyList<int> continuation, int window, int promptLen) => new(window, ctx =>
    {
        List<int> drafts = [];
        int generatedSoFar = ctx.History.Length - promptLen;
        for (int i = 0; i < window && generatedSoFar + i < continuation.Count; i++)
        {
            drafts.Add(continuation[generatedSoFar + i]);
        }

        return drafts;
    });

    // Proposes a provably out-of-continuation id at every position: under the same posture the target can only sample continuation tokens at those
    // positions, so each proposal mismatches by construction.
    private static ScriptedDraftHead WrongHead(IReadOnlyList<int> continuation, int window, int promptLen)
    {
        int forbidden = ForbiddenIdIn(continuation);
        return new ScriptedDraftHead(window, ctx =>
        {
            List<int> drafts = [];
            for (int i = 0; i < window; i++)
            {
                drafts.Add(forbidden);
            }

            return drafts;
        });
    }

    // First proposal replays the known continuation (accepted); the second is provably wrong, so acceptance stops at index 1 on every boundary.
    private static ScriptedDraftHead PrefixThenWrongHead(IReadOnlyList<int> continuation, int promptLen)
    {
        int forbidden = ForbiddenIdIn(continuation);
        return new ScriptedDraftHead(2, ctx =>
        {
            List<int> drafts = [];
            int generatedSoFar = ctx.History.Length - promptLen;
            if (generatedSoFar < continuation.Count)
            {
                drafts.Add(continuation[generatedSoFar]); // the match this boundary accepts
            }

            drafts.Add(forbidden); // the rejection this boundary stops at
            return drafts;
        });
    }

    private static ScriptedDraftHead EmptyHead() => new(4, _ => []);

    private static int ExpectedWindowedProposalCount(int tokensAfterFirst, int window)
    {
        int proposed = 0;
        int left = tokensAfterFirst;
        while (left > 0)
        {
            proposed += Math.Min(window, left);
            left -= Math.Min(window, left);
        }

        return proposed;
    }
}
