using Lair.Backends.Cpu;
using Lair.Kv;
using Lair.Loader;
using Lair.Models.Engine;
using Lair.Models.Scheduling;
using Lair.Sampling;
using Lair.Sampling.Drafting;

namespace Lair.Tests;

/// <summary>
/// Host-supplied drafted lanes through the scheduler, on a synthetic tiny model with no real fixture and no CUDA anywhere: an ordinary
/// submission — alone or merged with others — carries exactly the token stream, completion accounting, and step-composition counters it carried
/// before drafted lanes existed; a lane handed a scripted head produces that same stream boundary by boundary while its accepted/rejected windows land
/// on the scheduler's internal draft tallies; what a scheduled lane emits matches what the same head, model, and sampling posture produce through the
/// drafting seam directly, append for append; logprob capture is refused rather than quietly dropped; batched window verification is refused by name with
/// no scratch block ever taken; and a drafted sequence's sampler is its run's own authority, independent of any ordinary pipeline stepping beside it.
/// </summary>
[Trait("Category", "Mtp")]
[Trait("Category", "Scheduling")] // these gates exercise the control plane's own step loop, so both suites' filters reach them
[Collection("model-loaded")] // shares the serialized real-model lane with the other drafting suites so nothing maps two engines at once
public sealed class MtpSchedulerLaneTests : IDisposable
{
    private const int GenerationCeiling = 6;

    /// <summary>An id outside this synthetic vocabulary, so every run here ends on its generation ceiling rather than the file's real stop token.</summary>
    private const int NeverEos = 999;

    private static readonly SamplingParams Greedy = new() { Temperature = 0f };

    private readonly List<string> _tempFiles = [];

    // A deterministic continuation replayed as proposals: each position proposes what a non-drafted run of the same request and posture samples there,
    // so whole windows are accepted. Heads see prompt plus already-accepted tokens only — exactly what a drafted boundary sees.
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

    // A provably out-of-continuation id at every position: under the same posture the target can only sample continuation tokens there, so each proposal
    // mismatches by construction and acceptance dies at that boundary's first consulted draft.
    private static ScriptedDraftHead WrongHead(IReadOnlyList<int> continuation, int window)
    {
        int forbidden = ContinuationIds(continuation).Contains(0) ? 1 : 0;
        return new ScriptedDraftHead(window, _ => Enumerable.Repeat(forbidden, window).ToList());
    }

    // One accepted proposal per boundary followed by a provably wrong one: acceptance takes the prefix and rejects exactly that tail.
    private static ScriptedDraftHead PrefixThenWrongHead(IReadOnlyList<int> continuation, int promptLen)
    {
        int forbidden = ContinuationIds(continuation).Contains(0) ? 1 : 0;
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

    private static HashSet<int> ContinuationIds(IReadOnlyList<int> continuation) => [.. continuation];

    // ---------------------------------------------------------------- ordinary submissions keep their streams and composition counters

    [Fact]
    public async Task OrdinarySubmissions_StayTokenIdentical_AndCompositionCountersUnchanged_WhenNoDraftHeadIsSupplied()
    {
        string path = SyntheticLlamaGguf.Write("lane-ordinary");
        _tempFiles.Add(path);

        ScheduledRequest longPrompt = Request([1, 2, 3, 1, 2, 3, 1, 2], GenerationCeiling); // many chunk boundaries: overlaps the short sequence's decode steps
        ScheduledRequest shortPrompt = Request([1, 2], GenerationCeiling);

        SequenceOutcome[] baseline;

        using (LaneHarness soloA = new(path), soloB = new(path))
        {
            baseline = [
                await soloA.Scheduler.Submit(longPrompt, CancellationToken.None).Completion,
                await soloB.Scheduler.Submit(shortPrompt, CancellationToken.None).Completion,
            ];
        }

        SequenceOutcome[] merged;
        long mergedDecodeSteps;
        long mergedWindowSum;
        using (LaneHarness harness = new(path))
        {
            // Hooks park the scheduler thread briefly at each sequence's first sampled tokens, so both submissions certainly hold slots at once and
            // their decode steps overlap — which is what makes "these two ran together" evidence rather than a race on how fast forwards run.
            PipelineHandle a = harness.Scheduler.Submit(longPrompt with { OnTokenId = HoldingHook(3) }, CancellationToken.None);
            PipelineHandle b = harness.Scheduler.Submit(shortPrompt with { OnTokenId = HoldingHook(2) }, CancellationToken.None);

            merged = await Task.WhenAll(a.Completion, b.Completion);
            mergedDecodeSteps = harness.Scheduler.Stats.DecodeSteps;
            mergedWindowSum = harness.Scheduler.Stats.WindowSequenceSum;

            Assert.True(
                harness.Scheduler.PeakAdvancingPipelines >= 2,
                "the undrafted pair never shared a window — this gate needs merged composition to compare");
        }

        Assert.Equal(baseline[0].GeneratedTokens, merged[0].GeneratedTokens); // token-for-token identical rode or alone
        Assert.Equal(baseline[1].GeneratedTokens, merged[1].GeneratedTokens);
        Assert.All(merged, outcome => Assert.Equal(FinishReason.Length, outcome.FinishReason));

        using LaneHarness reference = new(path);
        SequenceOutcome[] referencePair = await RunTogether(
            reference,
            longPrompt with { OnTokenId = HoldingHook(3) }, // same hook shape as the merged run above: identical step structure on both sides of the comparison
            shortPrompt with { OnTokenId = HoldingHook(2) });

        AssertOutcomesEqual(baseline, referencePair); // the same pair through a fresh scheduler reproduces both streams exactly
        Assert.Equal(mergedDecodeSteps, reference.Scheduler.Stats.DecodeSteps); // step count unchanged with nothing drafted anywhere
        Assert.Equal(mergedWindowSum, reference.Scheduler.Stats.WindowSequenceSum); // merged occupancy counted identically

        Assert.Equal(0, reference.Scheduler.Stats.DraftedDecodeSteps); // every drafting counter reads zero for a scheduler nobody handed a head to
        Assert.Equal(0, reference.Scheduler.Stats.DraftsProposed);
        Assert.Equal(0, reference.Scheduler.Stats.DraftsAccepted);
        Assert.Equal(0, reference.Scheduler.Stats.DraftsRejected);
        Assert.Equal(0, reference.Scheduler.Stats.DraftMismatchedSteps);
    }

    // ---------------------------------------------------------------- host-supplied sequential lane: same stream, tallies on stats

    [Theory]
    [InlineData(true)]  // greedy posture, window of three drafts per boundary
    [InlineData(false)] // seeded sampling posture (seed fixed here), window of two
    public async Task DraftedLane_ScriptedOracleHead_OutputMatchesOrdinarySubmission_AndTalliesLandOnStats(bool greedy)
    {
        string path = SyntheticLlamaGguf.Write("lane-oracle");
        _tempFiles.Add(path);

        const int window = 3;
        SamplingParams sampling = greedy ? Greedy : new() { Temperature = 0.7f, TopK = 40, TopP = 1.0f, Seed = 20261129 };
        ScheduledRequest request = Request([1, 2, 3], GenerationCeiling) with { Sampling = sampling };

        SequenceOutcome undrafted;
        using (LaneHarness harness = new(path))
        {
            undrafted = await harness.Scheduler.Submit(request, CancellationToken.None).Completion;
        }

        Assert.Equal(GenerationCeiling, undrafted.CompletionTokens);

        using LaneHarness draftedRun = new(path);
        PipelineHandle handle = draftedRun.Scheduler.SubmitDrafted(
            request,
            DraftLane.SequentialDraftLane(OracleHead(undrafted.GeneratedTokens, window, request.PromptTokens.Length)),
            CancellationToken.None);

        SequenceOutcome outcome = await handle.Completion;
        SchedulerStats stats = draftedRun.Scheduler.Stats;

        Assert.Equal(FinishReason.Length, outcome.FinishReason);
        Assert.Equal(undrafted.GeneratedTokens, outcome.GeneratedTokens); // the drafted lane moved no token of this sequence
        Assert.Empty(outcome.LogProbs ?? []); // capture was not asked for on either posture here

        int expectedProposals = ExpectedWindowedProposalCount(GenerationCeiling - 1, window); // the first token came from prefill logits before any window ran
        Assert.Equal(expectedProposals, stats.DraftsProposed);
        Assert.Equal(expectedProposals, stats.DraftsAccepted); // an oracle head rejects nothing anywhere
        Assert.Equal(0, stats.DraftsRejected);
        Assert.Equal(0, stats.DraftMismatchedSteps);
        Assert.Equal(ExpectedWindowedStepCount(GenerationCeiling - 1, window), stats.DraftedDecodeSteps);

        // The drafted lane's emissions ride the decode-advance counter exactly as an undrafted run's would: its prefill-sampled first token rides the
        // prefill counter rather than a decode window, and every later emitted token rides this one — so completions stay accounted identically.
        Assert.Equal(stats.DecodeTokensAdvanced + stats.PrefillSampledTokens, outcome.CompletionTokens);
    }

    [Fact]
    public async Task DraftedLane_EveryBoundaryMismatch_OutputIdentical_AndTalliesReportRejections()
    {
        string path = SyntheticLlamaGguf.Write("lane-wrong");
        _tempFiles.Add(path);

        const int window = 4;
        ScheduledRequest request = Request([1, 2, 3], GenerationCeiling);

        SequenceOutcome undrafted;
        using (LaneHarness harness = new(path))
        {
            undrafted = await harness.Scheduler.Submit(request, CancellationToken.None).Completion;
        }

        using LaneHarness draftedRun = new(path);
        SequenceOutcome outcome = await draftedRun.Scheduler
            .SubmitDrafted(request, DraftLane.SequentialDraftLane(WrongHead(undrafted.GeneratedTokens, window)), CancellationToken.None)
            .Completion;

        SchedulerStats stats = draftedRun.Scheduler.Stats;

        Assert.Equal(undrafted.GeneratedTokens, outcome.GeneratedTokens); // rejected drafts changed nothing about the stream
        Assert.Equal(FinishReason.Length, outcome.FinishReason);

        int boundaries = GenerationCeiling - 1;
        Assert.Equal(boundaries, stats.DraftsProposed); // consultation stops at each boundary's first mismatch, so window width never inflates this
        Assert.Equal(0, stats.DraftsAccepted);
        Assert.Equal(boundaries, stats.DraftsRejected);
        Assert.Equal(boundaries, stats.DraftMismatchedSteps);
        Assert.Equal(boundaries, stats.DraftedDecodeSteps); // a mismatch ends its boundary at one ordinary step
    }

    [Fact]
    public async Task DraftedLane_MixedWindow_AcceptsPrefixRejectsTail_AndStatsMatchTheRun()
    {
        string path = SyntheticLlamaGguf.Write("lane-mixed");
        _tempFiles.Add(path);

        ScheduledRequest request = Request([1, 2, 3], GenerationCeiling); // ceiling of six against a window of two: [match,reject] twice, then one clamped match

        SequenceOutcome undrafted;
        using (LaneHarness harness = new(path))
        {
            undrafted = await harness.Scheduler.Submit(request, CancellationToken.None).Completion;
        }

        using LaneHarness draftedRun = new(path);
        SequenceOutcome outcome = await draftedRun.Scheduler
            .SubmitDrafted(
                request,
                DraftLane.SequentialDraftLane(PrefixThenWrongHead(undrafted.GeneratedTokens, request.PromptTokens.Length)),
                CancellationToken.None)
            .Completion;

        SchedulerStats stats = draftedRun.Scheduler.Stats;

        Assert.Equal(undrafted.GeneratedTokens, outcome.GeneratedTokens); // the accepted prefix plus each mismatch position's own target sample is exactly the reference stream
        Assert.Equal(FinishReason.Length, outcome.FinishReason);

        Assert.Equal(5, stats.DraftsProposed); // 2 + 2 + 1 (clamped tail window)
        Assert.Equal(3, stats.DraftsAccepted); // each boundary's accepted prefix plus the clamped single-match tail
        Assert.Equal(2, stats.DraftsRejected); // only consulted rejections count: a rejected window's later positions were never proposed to this seam
        Assert.Equal(2, stats.DraftMismatchedSteps); // only the two full-window boundaries reached a rejection position
    }

    // ---------------------------------------------------------------- lane equivalence against the drafting seam directly

    [Fact]
    public async Task ScheduledDraftLane_OutputAndTallies_MatchTheSameHeadRunDirectlyThroughTheSeam()
    {
        string path = SyntheticLlamaGguf.Write("lane-direct-equivalence");
        _tempFiles.Add(path);

        const int window = 3;
        ScheduledRequest request = Request([1, 2, 3], GenerationCeiling);

        SequenceOutcome undrafted;
        using (LaneHarness harness = new(path))
        {
            undrafted = await harness.Scheduler.Submit(request, CancellationToken.None).Completion;
        }

        IReadOnlyList<int> continuation = undrafted.GeneratedTokens;

        // The same head, model posture, and generation ceiling driven straight through the drafting seam: one prefill-sampled first token, then drafted
        // boundaries verifying with ordinary single-token forwards — what the bench arms measure.
        DraftedRunResult direct;
        int directSequenceLength;

        using CpuBackend seamBackend = new(threads: 1);
        using GgufFile seamGguf = GgufFile.Open(path);
        using TransformerModel seamModel = TransformerModel.Open(seamGguf, seamBackend, maxContextTokens: 64);
        using BlockPool seamPool = NewPool(seamModel, seamBackend);

        SpeculativeDecoder decoder = new(request.Sampling, OracleHead(continuation, window, request.PromptTokens.Length), seamModel.Desc.VocabSize);

        IKvSequence kv = seamPool.NewSequence();
        try
        {
            direct = RunDraftedThroughSeam(decoder, seamModel, kv, request, GenerationCeiling);
            directSequenceLength = kv.Length; // positions the drafted run fed: prompt plus every forwarded authoritative token
        }
        finally
        {
            kv.Dispose();
        }

        Assert.Equal(FinishReason.Length, direct.Reason);
        Assert.Equal(continuation, direct.Tokens);

        using LaneHarness scheduled = new(path);
        SequenceOutcome outcome = await scheduled.Scheduler
            .SubmitDrafted(request, DraftLane.SequentialDraftLane(OracleHead(continuation, window, request.PromptTokens.Length)), CancellationToken.None)
            .Completion;

        SchedulerStats stats = scheduled.Scheduler.Stats;

        Assert.Equal(direct.Tokens, outcome.GeneratedTokens); // the scheduler's lane and the seam agree token for token
        Assert.Equal(direct.Reason, outcome.FinishReason);
        Assert.Equal(directSequenceLength, request.PromptTokens.Length + outcome.CompletionTokens - 1); // the same append footprint on both paths: prompt positions plus every forwarded authoritative token — the last sampled token is never fed either way

        Assert.Equal(direct.Tallies.DraftsProposed, stats.DraftsProposed);
        Assert.Equal(direct.Tallies.DraftTokensAccepted, stats.DraftsAccepted);
        Assert.Equal(direct.Tallies.DraftsRejected, stats.DraftsRejected);
        Assert.Equal(direct.Tallies.MismatchedSteps, stats.DraftMismatchedSteps);
        Assert.Equal(direct.Tallies.StepsAdvanced, stats.DraftedDecodeSteps);
    }

    // ---------------------------------------------------------------- refusals: logprob capture and batched verify

    [Fact]
    public async Task DraftedSubmissionAskingLogProbCapture_RefusedNamingCapture_AndNothingAdmittedOrTallied()
    {
        string path = SyntheticLlamaGguf.Write("lane-logprob-refusal");
        _tempFiles.Add(path);

        using LaneHarness harness = new(path);

        int freeBefore = harness.Pool.FreeBlocks;
        int usedBefore = harness.Pool.UsedBlocks;

        ScheduledRequest capturing = Request([1, 2, 3], GenerationCeiling) with { LogProbTopN = 3 };

        SchedulerDraftingRefusalException refused = Assert.Throws<SchedulerDraftingRefusalException>(
            () => harness.Scheduler.SubmitDrafted(capturing, DraftLane.SequentialDraftLane(EmptyHead()), CancellationToken.None));

        Assert.Contains("refuses logprob capture", refused.Message, StringComparison.Ordinal);
        Assert.Equal(3, capturing.LogProbTopN); // the request itself is untouched by the refusal

        SchedulerStats stats = harness.Scheduler.Stats;
        Assert.Equal(0, stats.SequencesAdmitted); // no slot was taken for a refused submission...
        Assert.Equal(0, harness.Scheduler.AdvancingPipelineCount);
        Assert.Equal(0, stats.DraftedDecodeSteps);
        Assert.Equal(0, stats.DraftsProposed);
        Assert.Equal(freeBefore, harness.Pool.FreeBlocks); // ...no window opened or block spent...
        Assert.Equal(usedBefore, harness.Pool.UsedBlocks);

        // The same sequence undrafted still carries its logprob captures through this control plane's own sampling step: the refusal did not bypass capture, it declined to draft.
        SequenceOutcome capturingUndrafted = await harness.Scheduler.Submit(capturing, CancellationToken.None).Completion;
        Assert.Equal(GenerationCeiling, (capturingUndrafted.LogProbs ?? []).Count);
        Assert.Equal(GenerationCeiling, capturingUndrafted.CompletionTokens);

        // And drafting stays available for the same posture without capture — a refusal here is per submission, not a closed lane.
        SequenceOutcome drafted = await harness.Scheduler
            .SubmitDrafted(capturing with { LogProbTopN = null }, DraftLane.SequentialDraftLane(EmptyHead()), CancellationToken.None)
            .Completion;

        Assert.Equal(capturingUndrafted.GeneratedTokens, drafted.GeneratedTokens); // empty-window head: every boundary is one ordinary step through the drafted lane
        Assert.Empty(drafted.LogProbs ?? []); // a drafted run reports no captures — which is exactly why capture was refused on this lane rather than dropped
    }

    [Fact]
    public async Task DraftedSubmissionAskingBatchedVerify_RefusedNamingScratch_WithoutTouchingAnyBlock()
    {
        string path = SyntheticLlamaGguf.Write("lane-batched-refusal");
        _tempFiles.Add(path);

        using LaneHarness harness = new(path);

        int freeBefore = harness.Pool.FreeBlocks;
        int usedBefore = harness.Pool.UsedBlocks;

        DraftLane batched = new(EmptyHead(), DraftVerifyPosture.ScratchWindowForward);

        SchedulerDraftingRefusalException refused = Assert.Throws<SchedulerDraftingRefusalException>(
            () => harness.Scheduler.SubmitDrafted(Request([1, 2, 3], GenerationCeiling), batched, CancellationToken.None));

        Assert.Contains("carries no batched draft-verify lane", refused.Message, StringComparison.Ordinal);
        Assert.Contains("transient scratch", refused.Message, StringComparison.Ordinal);

        SchedulerStats stats = harness.Scheduler.Stats;
        Assert.Equal(0, stats.SequencesAdmitted);
        Assert.Equal(0, stats.DraftedDecodeSteps);
        Assert.Equal(freeBefore, harness.Pool.FreeBlocks); // no scratch sequence was opened: the refusal never reached a forward at all
        Assert.Equal(usedBefore, harness.Pool.UsedBlocks);

        // The sequential posture this scheduler does carry still runs on the same request and pool — proof the refusal is posture-specific rather than drafting being switched off.
        SequenceOutcome sequential = await harness.Scheduler
            .SubmitDrafted(Request([1, 2, 3], GenerationCeiling), DraftLane.SequentialDraftLane(EmptyHead()), CancellationToken.None)
            .Completion;

        Assert.Equal(FinishReason.Length, sequential.FinishReason);
        Assert.Equal(0, harness.Scheduler.AdvancingPipelineCount); // the lane finished and gave its slot back
    }

    // ---------------------------------------------------------------- drafted lanes never ride a merged window

    [Fact]
    public async Task DraftedLane_AdvancesOutsideMergedWindows_WhileOrdinarySequencesStillMergeAndStreamIndependently()
    {
        string path = SyntheticLlamaGguf.Write("lane-no-merge");
        _tempFiles.Add(path);

        ScheduledRequest longPrompt = Request([1, 2, 3, 1, 2, 3, 1, 2], GenerationCeiling); // prefills across many boundaries while the others decode
        ScheduledRequest shortPrompt = Request([1, 2], GenerationCeiling);
        ScheduledRequest draftedRequest = Request([1, 2, 3], GenerationCeiling);

        SequenceOutcome pairFirst;
        SequenceOutcome pairSecond;
        using (LaneHarness baseline = new(path))
        {
            PipelineHandle pairA = baseline.Scheduler.Submit(longPrompt with { OnTokenId = HoldingHook(3) }, CancellationToken.None);
            PipelineHandle pairB = baseline.Scheduler.Submit(shortPrompt with { OnTokenId = HoldingHook(2) }, CancellationToken.None);

            SequenceOutcome[] pairOutcomes = await Task.WhenAll(pairA.Completion, pairB.Completion);
            pairFirst = pairOutcomes[0];
            pairSecond = pairOutcomes[1];

            Assert.True(
                baseline.Scheduler.PeakAdvancingPipelines >= 2 && baseline.Scheduler.Stats.WindowSequenceSum > baseline.Scheduler.Stats.DecodeSteps,
                "the ordinary pair never merged — the comparison below needs a run that did");
        }

        List<int> firstStream = [];
        List<int> secondStream = [];
        List<int> draftedStreamed = [];

        using LaneHarness harness = new(path);

        Action<int> firstHook = HoldingHook(3); // built once per pipeline: the hold budget counts this sequence's first sampled tokens, not every hook call
        Action<int> secondHook = HoldingHook(2);

        PipelineHandle a = harness.Scheduler.Submit(longPrompt with { OnTokenId = token => { firstHook(token); firstStream.Add(token); } }, CancellationToken.None);
        PipelineHandle b = harness.Scheduler.Submit(shortPrompt with { OnTokenId = token => { secondHook(token); secondStream.Add(token); } }, CancellationToken.None);

        // The drafted lane streams through its own hook too, and the drafting seam itself decides which tokens stream: a continuing token yes, the
        // token that hits the ceiling no — exactly as an ordinary decode step's hook is called. Every hook here runs on the scheduler thread, so the
        // lists have one writer; the awaits below establish what this test reads.
        PipelineHandle c = harness.Scheduler.SubmitDrafted(
            draftedRequest with { OnTokenId = streamed => draftedStreamed.Add(streamed) },
            DraftLane.SequentialDraftLane(EmptyHead()), // proposals of nothing: every boundary is one ordinary step through the drafted lane, so its stream shape is directly comparable
            CancellationToken.None);

        SequenceOutcome[] outcomes = await Task.WhenAll(a.Completion, b.Completion, c.Completion);
        SchedulerStats stats = harness.Scheduler.Stats;

        AssertOutcomesEqual([pairFirst, pairSecond], [outcomes[0], outcomes[1]]); // the ordinary pair is untouched by a drafted sequence advancing beside it

        Assert.Equal(GenerationCeiling - 1, firstStream.Count);
        Assert.Equal(GenerationCeiling - 1, secondStream.Count);
        Assert.Equal(firstStream, outcomes[0].GeneratedTokens.Take(GenerationCeiling - 1)); // every continuing token streamed, in order, and only the ceiling-final one did not
        Assert.Equal(secondStream, outcomes[1].GeneratedTokens.Take(GenerationCeiling - 1));

        Assert.Equal(GenerationCeiling - 1, draftedStreamed.Count); // same streaming shape through the drafted lane as through a merged window
        Assert.Equal(draftedStreamed, outcomes[2].GeneratedTokens.Take(GenerationCeiling - 1));
        Assert.Equal(outcomes[0].GeneratedTokens, outcomes[2].GeneratedTokens); // an empty-window head changes nothing about what this sequence samples

        // Merged windows carried only the ordinary sequences: each one's prefill-sampled first token rides the prefill counter rather than a decode window, so what
        // window occupancy accounts for is exactly their remaining advances — and the drafted lane contributed none of it at any boundary.
        long ordinaryDecodeAdvances = outcomes[0].CompletionTokens + outcomes[1].CompletionTokens - 2;
        Assert.Equal(ordinaryDecodeAdvances, stats.WindowSequenceSum);
        Assert.True(
            harness.Scheduler.PeakAdvancingPipelines >= 2 && stats.WindowSequenceSum > stats.DecodeSteps,
            $"the ordinary pair stopped merging when a drafted lane advanced beside them: {stats.WindowSequenceSum} pipeline steps across {stats.DecodeSteps} windows");

        Assert.Equal(3, stats.SequencesAdmitted); // all three held slots; the cap bound nothing here
        Assert.Equal(0, harness.Scheduler.AdvancingPipelineCount);
    }

    [Fact]
    public async Task DraftedSequenceRunningBesideAnOrdinaryOne_SamplesFromItsOwnStream_AndBothFinishOnTheirCeilings()
    {
        string path = SyntheticLlamaGguf.Write("lane-sampler-authority");
        _tempFiles.Add(path);

        // Seeded posture on both sequences: each owns one RNG stream for its whole run — the drafted sequence's through its decoder, the ordinary one
        // through this control plane's per-pipeline sampler. Neither draws are shared or interleaved with the other's.
        SamplingParams seeded = new() { Temperature = 0.6f, TopK = 40, TopP = 1.0f, Seed = 20261131 };

        ScheduledRequest draftedRequest = Request([1, 2, 3], GenerationCeiling) with { Sampling = seeded };
        ScheduledRequest ordinaryRequest = Request([1, 2, 3, 4], GenerationCeiling) with { Sampling = seeded };

        SequenceOutcome draftedAlone;
        SequenceOutcome ordinaryAlone;
        using (LaneHarness soloA = new(path))
        using (LaneHarness soloB = new(path))
        {
            draftedAlone = await soloA.Scheduler.Submit(draftedRequest, CancellationToken.None).Completion;
            ordinaryAlone = await soloB.Scheduler.Submit(ordinaryRequest, CancellationToken.None).Completion;
        }

        SequenceOutcome draftedStreamed;
        using (LaneHarness harness = new(path))
        {
            PipelineHandle ordinary = harness.Scheduler.Submit(ordinaryRequest, CancellationToken.None);
            PipelineHandle drafted = harness.Scheduler.SubmitDrafted(
                draftedRequest,
                DraftLane.SequentialDraftLane(EmptyHead()),
                CancellationToken.None);

            // The drafted lane runs undrafted-posture sampling here (an empty-window head proposes nothing, so each boundary is one ordinary step) while an
            // ordinary pipeline advances in the same windows: what must not change is each sequence's own draws.
            SequenceOutcome[] outcomes = await Task.WhenAll(ordinary.Completion, drafted.Completion);

            Assert.Equal(draftedAlone.GeneratedTokens, outcomes[1].GeneratedTokens); // its sampler stream was not advanced by anything stepping beside it
            Assert.Equal(ordinaryAlone.GeneratedTokens, outcomes[0].GeneratedTokens);
            draftedStreamed = outcomes[1];
        }

        using LaneHarness scriptedOracle = new(path);
        SequenceOutcome oracle = await scriptedOracle.Scheduler
            .SubmitDrafted(draftedRequest, DraftLane.SequentialDraftLane(OracleHead(draftedAlone.GeneratedTokens, 2, draftedRequest.PromptTokens.Length)), CancellationToken.None)
            .Completion;

        Assert.Equal(draftedStreamed.GeneratedTokens, oracle.GeneratedTokens); // an accepting head over the same seeded posture draws the identical stream
    }

    public void Dispose()
    {
        foreach (string path in _tempFiles)
        {
            try
            {
                File.Delete(path);
            }
            catch (IOException)
            {
                // A model still holding its mmap view keeps the file on Windows; the temp directory absorbs it.
            }
        }

        _tempFiles.Clear();
    }

    private static ScheduledRequest Request(int[] promptTokens, int maxTokens) => new()
    {
        PromptTokens = promptTokens,
        MaxTokens = maxTokens,
        Sampling = Greedy,
        EosId = NeverEos, // a stop id outside this vocabulary keeps every run on the length path rather than the model's real end token
    };

    private static ScriptedDraftHead EmptyHead() => new(4, _ => []);

    /// <summary>Parks the scheduler thread briefly at a sequence's first sampled tokens, so a submission arriving after it certainly finds this sequence still holding its slot and their decode steps overlap. Same posture as the scheduling suite uses for its cap gates; hooks never move a token.</summary>
    private static Action<int> HoldingHook(int times)
    {
        int remaining = times;
        return _ =>
        {
            if (remaining-- > 0)
            {
                Thread.Sleep(12);
            }
        };
    }

    private static async Task<SequenceOutcome[]> RunTogether(LaneHarness harness, ScheduledRequest first, ScheduledRequest second)
    {
        PipelineHandle a = harness.Scheduler.Submit(first, CancellationToken.None);
        PipelineHandle b = harness.Scheduler.Submit(second, CancellationToken.None);
        return await Task.WhenAll(a.Completion, b.Completion);
    }

    private static void AssertOutcomesEqual(SequenceOutcome[] expected, SequenceOutcome[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].FinishReason, actual[i].FinishReason);
            Assert.Equal(expected[i].CompletionTokens, actual[i].CompletionTokens);
            Assert.Equal(expected[i].GeneratedTokens, actual[i].GeneratedTokens); // token-for-token identical whether drafted or not
        }
    }

    // The drafting seam driven directly: prefill logits sample the first token with no forward, then each boundary verifies authoritative tokens through
    // ordinary single-token forwards — what the drafting bench arms measure for accept-rate and multiplier reporting.
    private static DraftedRunResult RunDraftedThroughSeam(
        SpeculativeDecoder decoder,
        TransformerModel model,
        IKvSequence kv,
        ScheduledRequest request,
        int generationCeiling) => decoder.RunDrafted(
            (token, sequence) => model.DecodeNext(token, sequence),
            () =>
            {
                _ = model.Prefill(request.PromptTokens, kv);
                return model.LastLogits();
            },
            kv,
            request.PromptTokens,
            generationCeiling,
            eosId: NeverEos);

    private static BlockPool NewPool(TransformerModel model, CpuBackend backend) =>
        new(blockTokens: 4, layerCount: model.Desc.LayerCount, kvHeads: model.Desc.KvHeadCount, headDim: model.Desc.HeadDim, capacityBlocks: 48, backend);

    // Window arithmetic mirroring how a drafted boundary clamps its proposals to remaining budget: full windows while budget allows, then one truncated tail.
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

    private static int ExpectedWindowedStepCount(int tokensAfterFirst, int window)
    {
        int steps = 0;
        int left = tokensAfterFirst;
        while (left > 0)
        {
            left -= Math.Min(window, left);
            steps++;
        }

        return steps;
    }

    /// <summary>One synthetic model, pool, and scheduler over it: the shape every comparison here runs against. Single-threaded CPU posture only — nothing in this suite touches a device backend.</summary>
    private sealed class LaneHarness : IDisposable
    {
        public GgufFile Gguf { get; }
        public CpuBackend Backend { get; }
        public TransformerModel Model { get; }
        public BlockPool Pool { get; }
        public GenerationScheduler Scheduler { get; }

        public LaneHarness(string modelPath)
        {
            Gguf = GgufFile.Open(modelPath);
            Backend = new CpuBackend(threads: 1);
            Model = TransformerModel.Open(Gguf, Backend, maxContextTokens: 64);
            Pool = NewPool(Model, Backend);
            Scheduler = new GenerationScheduler(Model, Pool, maxBatchTokens: 2, cache: null, modelName: "lane-model");
        }

        public void Dispose()
        {
            Scheduler.Dispose();
            Pool.Dispose();
            Model.Dispose();
            Gguf.Dispose();
            Backend.Dispose();
        }
    }
}
