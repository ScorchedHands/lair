using Lair.Kv;
using Lair.Models.Scheduling;
using Lair.Sampling;
using Lair.Sampling.Drafting;

namespace Lair.Models.Engine;

/// <summary>
/// CPU-only batched speculative-draft verification over one bounded single-forward window: the whole draft window is forwarded once against a scratch
/// sequence (<see cref="TransformerModel.DraftVerifyWindow"/>) and its rows are read accept-prefix, exactly as
/// <see cref="SpeculativeDecoder"/> reads one forward per authoritative token. The boundary's sampling authority is identical — this run's own seeded
/// <see cref "Sampler"/> plus the same penalty/bias transforms over this sequence's history at every draw — so a batched run and a sequential run of the
/// same head, model and posture decide token for token in the same order off the same logits rows. What differs is only how those rows were produced:
/// one window forward instead of one decode step per consulted position.
///
/// A rejected draft never reaches the served sequence. The window's speculative tokens are forwarded against scratch storage that shares this
/// sequence's committed prefix blocks read-only, so a wrong proposal writes bytes nothing but the scratch ever sees; when the boundary ends, exactly the
/// rows verification consumed — the pending token and each accepted draft, in feed order — are copied region-for-region into <see cref="IKvSequence"/> at
/// the positions an undrafted run would have appended them to. Positions past the last consumed row stay unwritten: a rejected tail is never fed, so it
/// cannot advance sequence length or disturb the sampler, and every byte that lands in the served cache is bit-for-bit what feeding that authoritative
/// token alone produced. Scratch storage is released at each boundary, returning its own blocks to the pool while the shared prefix references drop back.
/// </summary>
public sealed class BatchedDraftVerifier : IDisposable
{
    private readonly SamplingParams _params;
    private readonly Sampler _sampler;
    private readonly IDraftHead _head;
    private readonly TransformerModel _model;
    private readonly IKvPool _pool;
    private readonly int _vocabSize;
    private readonly List<int> _generated = [];

    // The logits row the most recent accepted sample came from, snapshotted after transforms so a draft head sees exactly what was sampled from —
    // the same authority SpeculativeDecoder hands its head.
    private float[]? _lastSampledLogits;
    private int _pendingToken;
    private bool _started;

    public BatchedDraftVerifier(SamplingParams sampling, IDraftHead head, TransformerModel model, IKvPool pool)
    {
        ArgumentNullException.ThrowIfNull(sampling);
        ArgumentNullException.ThrowIfNull(head);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(pool);

        _params = sampling;
        _sampler = new Sampler(sampling); // one RNG stream for this run's whole sequence, like a pipeline owns its sampler
        _head = head;
        _model = model;
        _pool = pool;
        _vocabSize = model.Desc.VocabSize;

        if (head.MaxDraftTokens == 0)
        {
            throw new InvalidOperationException(
                $"draft cap {head.MaxDraftTokens} is not a positive window: this seam advances one bounded verify window per boundary and needs at least one row.");
        }
    }

    /// <summary>Accept-rate accounting accumulated across every boundary of this run, in the same counters a sequential drafted run fills.</summary>
    public MtpTallies Tallies { get; } = new();

    /// <summary>The authoritative generated stream so far (the stop token is never part of it).</summary>
    public IReadOnlyList<int> Generated => _generated;

    /// <summary>The last accepted sample awaiting its next decode forward.</summary>
    public int PendingToken => _pendingToken;

    /// <summary>True once the first generated token has been sampled from prefill logits.</summary>
    public bool Started => _started;

    /// <summary>Window forwards this run has spent — one per boundary, where a sequential drafted run spends one decode step per consulted position.</summary>
    public long WindowForwards { get; private set; }

    /// <summary>The rows the most recent window carried: one row per proposal plus the pending token's own row, clamped to what this run may still generate.</summary>
    public int LastWindowRows { get; private set; }

    /// <summary>
    /// Samples this run's first generated token from already-computed prefill logits, exactly as <see cref="SpeculativeDecoder.StartFromLogits"/> does:
    /// transforms over the history so far (the prompt), one sample, and no forward. Returns null when that sample is <paramref name="eosId"/> — the
    /// sequence finished before any drafting happened, exactly as an undrafted run would finish at eos on its first logits row.
    /// </summary>
    public int? StartFromLogits(Span<float> logits, IReadOnlyList<int> promptTokens, int eosId)
    {
        ArgumentNullException.ThrowIfNull(promptTokens);

        if (_started)
        {
            throw new InvalidOperationException("this drafted run already sampled its first token; advance it with Advance instead.");
        }

        int first = SampleAuthority(logits, promptTokens);
        _lastSampledLogits = [.. logits]; // snapshot after transforms: what the sampler actually saw
        if (first == eosId)
        {
            return null;
        }

        _generated.Add(first);
        _pendingToken = first;
        _started = true;
        return first;
    }

    /// <summary>
    /// Advances one drafted decode boundary through a single batched verify window. The draft head proposes from this run's history and last sampled
    /// logits exactly as in the sequential path; the clamped window is then forwarded once against scratch storage over its own read-only view of this
    /// sequence's committed prefix, and rows are consulted accept-prefix in feed order: a proposal counts as accepted when it equals the target's own
    /// sample at that position, the first mismatch ends acceptance while its target token is still emitted as authoritative output, and every proposal
    /// from that position on was never consumed — so none of those rows' bytes are committed. Eos ends the boundary with <see cref="FinishReason.Eos"/>
    /// (the stop token is not emitted); exhausting the generation ceiling ends it with <see cref="FinishReason.Length"/> after that final token's normal
    /// emit-and-check, mirroring the served decode loop step for step. Requires a started run and remaining budget.
    /// </summary>
    public DraftedAdvance Advance(
        IKvSequence kv,
        IReadOnlyList<int> promptTokens,
        int generationTokenCeiling,
        int eosId,
        Action<int>? onTokenId = null)
    {
        ArgumentNullException.ThrowIfNull(kv);
        ArgumentNullException.ThrowIfNull(promptTokens);

        if (!_started)
        {
            throw new InvalidOperationException("a drafted run must sample its first token from prefill logits before advancing decode.");
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(generationTokenCeiling);
        if (_generated.Count >= generationTokenCeiling)
        {
            throw new InvalidOperationException($"this sequence already holds {_generated.Count} generated tokens at a ceiling of {generationTokenCeiling}.");
        }

        // The window never outruns the remaining budget: proposals beyond what this run may still generate are not consulted.
        int budgetLeft = generationTokenCeiling - _generated.Count;
        IReadOnlyList<int> proposalsRaw = _head.Propose(new DraftProposalContext(_vocabSize, BuildHistory(promptTokens), _lastSampledLogits));
        int window = Math.Min(proposalsRaw.Count, budgetLeft);
        List<int> proposals = new(window);
        for (int i = 0; i < window; i++)
        {
            proposals.Add(proposalsRaw[i]);
        }

        // Comparison at proposal index j reads the logits row of the token fed before it: a boundary consults `window` positions, and those rows come
        // from feeding the pending token plus every earlier draft position. An empty window is still one row — an ordinary decode step through the
        // drafted path — so the forward always carries at least the pending token.
        int rows = Math.Max(1, window);
        List<int> windowTokens = new(rows) { _pendingToken };
        for (int i = 0; i < rows - 1 && i + 1 < proposals.Count; i++)
        {
            // Row r feeds proposal r-1: the last proposal of a window is only ever compared, never fed by this boundary.
            windowTokens.Add(proposals[i]);
        }

        int committedLength = kv.Length;
        using DraftVerifyScratch scratch = DraftVerifyScratch.Open(_pool, _model, kv);

        Span<float> allRows = _model.DraftVerifyWindow(windowTokens, scratch.Sequence); // a window this seam cannot carry in one sub-batch refuses here, before any row is consulted or committed

        LastWindowRows = rows;
        WindowForwards++;

        int accepted = 0;
        int comparisons = 0;
        int? mismatchIndex = null;
        FinishReason? finished = null;
        List<int> emitted = [];
        int pending = _pendingToken;
        int rowsConsumed = 0;

        // The consult order is the sequential path's loop, row for row: each consumed row stands for one ordinary decode step of this sequence — its fed
        // token was authoritative (the pending sample, then each accepted draft), so whatever it committed to KV is what an undrafted run would have committed.
        while (true)
        {
            if (rowsConsumed >= rows)
            {
                throw new InvalidOperationException(
                    $"internal seam invariant: this boundary consulted more rows than its {rows}-row verify window carries.");
            }

            Span<float> logits = allRows.Slice(rowsConsumed * _vocabSize, _vocabSize);
            int next = SampleAuthority(logits, promptTokens);
            rowsConsumed++; // one row of the window stands for one decode step this boundary would have run on that token

            if (next == eosId)
            {
                finished = FinishReason.Eos; // the stop token ends the sequence and is never emitted or forwarded on
                break;
            }

            _lastSampledLogits = [.. logits]; // snapshot after transforms: what this boundary's sampler actually saw

            bool hasProposal = accepted < proposals.Count;
            if (hasProposal)
            {
                comparisons++;
                if (proposals[accepted] != next)
                {
                    mismatchIndex = accepted; // this position's draft was rejected, but the target's own sample still belongs to the output stream
                }
            }

            bool matched = hasProposal && proposals[accepted] == next;

            emitted.Add(next);
            _generated.Add(next);

            if (matched)
            {
                accepted++; // the proposal outcome is recorded even when this very token finishes the ceiling — it was consulted and verified
            }

            bool lengthFinished = _generated.Count >= generationTokenCeiling;
            if (!lengthFinished)
            {
                pending = next;
                onTokenId?.Invoke(next); // the served decode loop reports a continuing step's token, not the one that hit the ceiling
            }

            if (lengthFinished)
            {
                finished = FinishReason.Length; // same emit-then-check order as the served decode loop: this token counts, then the ceiling finishes
                break;
            }

            if (!matched)
            {
                break; // an empty window ends the boundary at one ordinary step; a mismatch ends acceptance and its later proposals were never consulted or fed
            }

            // A fully consumed window ends here: every remaining position of this run continues at the next boundary, so no sampling happens beyond what
            // the drafts covered.
            if (accepted == proposals.Count)
            {
                break;
            }
        }

        _pendingToken = pending;

        // Commit exactly the rows this boundary consumed: the pending token's own row and each accepted draft, in feed order, at the positions an
        // undrafted run would have appended them to. Rows past the last consumed position — every rejected proposal's speculative row — are dropped with
        // the scratch sequence instead of reaching the served cache.
        for (int i = 0; i < rowsConsumed; i++)
        {
            int position = committedLength + i;
            kv.Append();
            _model.CopyDraftVerifiedTokenRegion(scratch.Sequence, position, kv, position);
        }

        DraftStepOutcome outcome = new(emitted, comparisons, accepted) { FirstMismatchIndex = mismatchIndex };
        Tallies.Record(outcome);

        return new DraftedAdvance(emitted, outcome, finished);
    }

    /// <summary>
    /// Whole-run convenience: starts from a caller-supplied read of the prompt window's logits (the same row an undrafted pipeline samples its first token
    /// from), then advances drafted boundaries until eos or the generation ceiling. Returns the finish reason, the authoritative token stream, and the
    /// accumulated accept tallies — the same shape <see cref="SpeculativeDecoder.RunDrafted"/> reports, so both arms' tallies compare directly.
    /// </summary>
    public DraftedRunResult RunDrafted(
        Func<Span<float>> prefillLogitsReader,
        IKvSequence kv,
        IReadOnlyList<int> promptTokens,
        int generationTokenCeiling,
        int eosId,
        Action<int>? onTokenId = null)
    {
        ArgumentNullException.ThrowIfNull(prefillLogitsReader);

        if (StartFromLogits(prefillLogitsReader(), promptTokens, eosId) is null)
        {
            return new DraftedRunResult(FinishReason.Eos, [], Tallies.Snapshot());
        }

        while (true)
        {
            DraftedAdvance step = Advance(kv, promptTokens, generationTokenCeiling, eosId, onTokenId);
            if (step.Finished is FinishReason reason)
            {
                return new DraftedRunResult(reason, [.. _generated], Tallies.Snapshot());
            }
        }
    }

    // Transforms this run's own sampling authority applies over its history before every draw — penalties scaled by this sequence's prompt plus
    // already-generated tokens and per-token logit biases added in place — identical to what a served pipeline does on the logits row it samples from,
    // and identical to what SpeculativeDecoder applies on each of its verify rows. A window row is mutated exactly as a decode step's forward buffer was;
    // nothing downstream re-reads it after sampling.
    private int SampleAuthority(Span<float> row, IReadOnlyList<int> promptTokens)
    {
        if (_params.HasLogitTransform)
        {
            SamplingTransforms.Apply(row, _params, promptTokens, _generated);
        }

        return _sampler.Sample(row);
    }

    // Fresh history array per proposal: prompt plus every accepted sample so far, the same view a served pipeline's transform authority sees at its own
    // sampling boundary. Built fresh rather than shared because head implementations may hand it around freely within one Propose call.
    private int[] BuildHistory(IReadOnlyList<int> promptTokens)
    {
        int[] history = new int[promptTokens.Count + _generated.Count];
        for (int i = 0; i < promptTokens.Count; i++)
        {
            history[i] = promptTokens[i];
        }

        for (int i = 0; i < _generated.Count; i++)
        {
            history[promptTokens.Count + i] = _generated[i];
        }

        return history;
    }

    public void Dispose()
    {
        // Nothing this type owns outlives a run: scratch sequences are opened and released per boundary. Dispose exists so hosts can hold the verifier
        // in a using block beside the model and pool it draws from.
    }
}

/// <summary>
/// The bounded scratch storage one batched draft-verify window runs against: a fresh sequence on the same paged KV pool as the served sequence, whose
/// committed prefix is present without being recomputed. Whole blocks of that prefix are adopted read-only through the pool's refcounts — an adopted block
/// never gains writes and cannot be evicted out from under this view while it holds its reference — and positions inside a partial tail block are seeded by
/// copying each token's stored region, so every row of the window attends exactly the bytes the served sequence already holds. The window's own rows then
/// append into this scratch sequence's private blocks; rejected ones die with it. Disposing releases only what this view opened: its adopted references drop
/// and its private blocks return to the pool's free list, while the served sequence keeps its own ownership untouched.
/// </summary>
internal sealed class DraftVerifyScratch : IDisposable
{
    private readonly IKvPool _pool;
    private readonly IKvSequence _scratch;

    private DraftVerifyScratch(IKvPool pool, IKvSequence scratch)
    {
        _pool = pool;
        _scratch = scratch;
    }

    /// <summary>The sequence a verify window may forward against — its length mirrors the served sequence's committed length exactly.</summary>
    public IKvSequence Sequence => _scratch;

    public static DraftVerifyScratch Open(IKvPool pool, TransformerModel model, IKvSequence live)
    {
        ArgumentNullException.ThrowIfNull(pool);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(live);

        int blockTokens = pool.BlockTokens;
        int committed = live.Length;
        IKvSequence scratch = pool.NewSequence();

        try
        {
            // Adopt every whole committed block, in table order: adoption must proceed from position 0 without gaps, and each adopted block carries its own
            // reference on top of the served sequence's ownership.
            int fullBlocks = committed / blockTokens;
            for (int b = 0; b < fullBlocks; b++)
            {
                int physicalBlockId = live.BlockFor(b * blockTokens);
                pool.AddRef(physicalBlockId);
                scratch.MarkAdopted(physicalBlockId, b * blockTokens);
            }

            if (fullBlocks > 0)
            {
                scratch.SetLength(fullBlocks * blockTokens);
            }

            // Seed the partial tail — positions inside a block that is not whole on this sequence — by region copy rather than re-forwarding them: their
            // bytes already exist in the served cache, and copying them leaves every window row's causal read bit-identical to what stepping would leave.
            for (int position = fullBlocks * blockTokens; position < committed; position++)
            {
                scratch.Append();
                model.CopyDraftVerifiedTokenRegion(live, position, scratch, position);
            }

            if (scratch.Length != committed)
            {
                throw new InvalidOperationException(
                    $"draft-verify scratch seeded {scratch.Length} positions against a served sequence holding {committed}: the window must read exactly what this sequence already wrote.");
            }

            return new DraftVerifyScratch(pool, scratch);
        }
        catch
        {
            scratch.Dispose(); // an aborted seed releases every reference and block it took before failing
            throw;
        }
    }

    public void Dispose() => _scratch.Dispose();
}
