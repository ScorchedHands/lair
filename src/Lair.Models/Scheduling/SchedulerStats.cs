namespace Lair.Models.Scheduling;

/// <summary>
/// Live engine counters a <see cref="GenerationScheduler"/> maintains while it runs. Every value is a plain
/// cumulative count updated at step boundaries and sequence completion on the scheduler thread only — no
/// allocation, no lock beyond the gate the step already holds — so observing them costs nothing measurable to
/// generation itself. Readers see each field as an atomically published long; pairs of fields are read-your-writes
/// consistent per field but not snapped transactionally across fields.
/// </summary>
public sealed class SchedulerStats
{
    // Written on the scheduler thread only (every step and every finish runs under the gate); volatile reads make
    // each value visible to observer threads without locking them out of the gate.

    /// <summary>Decode steps the loop has executed since the scheduler opened.</summary>
    public long DecodeSteps;

    /// <summary>Total microseconds spent inside decode windows across all executed steps.</summary>
    public long DecodeWindowMicrosTotal;

    /// <summary>Sum over decode steps of how many sequences advanced in that step — divide by <see cref="DecodeSteps"/> for average batch occupancy.</summary>
    public long WindowSequenceSum;

    /// <summary>Prefill chunks forwarded since the scheduler opened.</summary>
    public long PrefillChunksIssued;

    /// <summary>Prompt tokens prefilled (forwarded through the engine) across all those chunks.</summary>
    public long PrefillTokensForwarded;

    /// <summary>Total microseconds spent inside prefill chunk forwards across all executed steps — the step-time side of the same accounting <see cref="DecodeWindowMicrosTotal"/> carries for decode windows.</summary>
    public long PrefillStepMicrosTotal;

    /// <summary>Sum over prefill chunks of how many sub-batched forwards each one ran under this engine's row window — divide by <see cref="PrefillChunksIssued"/> for average sub-batches per step. Kept apart from chunk token count because a budget bounds the width and a buffer ceiling bounds the rows.</summary>
    public long PrefillSubBatchSum;

    /// <summary>Prefill chunks this scheduler issued under an engine whose row window is narrowed by a declared prefill-buffer ceiling — zero whenever no such ceiling binds, so it reads apart from <see cref="PrefillChunksIssued"/> without reshaping it.</summary>
    public long ClampedPrefillChunksIssued;

    /// <summary>Widest prefill sub-batch this scheduler has ever handed the engine, sampled at each issued chunk — never past what that engine's row window allows, a declared prefill-buffer ceiling included.</summary>
    public int PeakPrefillSubBatchRows;

    /// <summary>Tokens advanced by decode steps — every generated token except a final eos, so it matches outcomes' completion counts. Includes the authoritative tokens each drafted lane emitted at its boundaries (see <see cref="DraftedDecodeSteps"/>), which is what keeps this counter equal to the sum of finished sequences' completions whether a sequence stepped merged, alone, or drafted.</summary>
    public long DecodeTokensAdvanced;

    /// <summary>Prompt tokens sampled out of prefill logits but never forwarded: the first generated token of each sequence that prefilled to completion and did not end on eos there.</summary>
    public long PrefillSampledTokens;

    // Drafted-lane tallies, folded in from the same per-boundary draft/verify outcome a drafted run reports (DraftStepOutcome), so these counters say
    // exactly what this scheduler's drafted sequences proposed and accepted. They stay here: nothing publishes them onto the monitor stream or any other
    // served surface, and every one of them reads zero for a scheduler nobody handed a draft head to — which is what makes an ordinary run's stats
    // indistinguishable from before drafted lanes existed.

    /// <summary>Decode boundaries advanced through host-supplied drafted lanes — the counterpart, across this scheduler's drafted streams, of each run's own steps-advanced tally.</summary>
    public long DraftedDecodeSteps;

    /// <summary>Draft tokens proposed across every drafted boundary: the accept-rate denominator, matching what each run's head consulted.</summary>
    public long DraftsProposed;

    /// <summary>Proposals that matched the target's own sample at their position — accepted drafts whose fed forwards wrote the sequence's KV.</summary>
    public long DraftsAccepted;

    /// <summary>Proposals consulted and never accepted: rejected at each boundary's first mismatch, including every later position of that window that was never fed to the model.</summary>
    public long DraftsRejected;

    /// <summary>Drafted boundaries where a proposal mismatched before its whole window was consumed — one per run whose acceptance stopped short.</summary>
    public long DraftMismatchedSteps;

    /// <summary>Tokens produced by sequences that ended in a failed step (batch or context faults).</summary>
    public long FailedSequenceTokens;

    /// <summary>Sequences admitted into the active set since the scheduler opened.</summary>
    public long SequencesAdmitted;

    /// <summary>Sequences whose leading prompt blocks were adopted from the prefix cache at admission.</summary>
    public long CacheHitSequences;

    /// <summary>Prompt tokens skipped by those adoptions — recomputed nowhere, prefilled as if present.</summary>
    public long CacheSkippedTokens;

    /// <summary>Cumulative count over sequences of every full prompt block published into the prefix cache after prefill (renewals included).</summary>
    public long CachePublishedBlocksTotal;

    /// <summary>Prompt tokens covered by those publications.</summary>
    public long CachePublishedTokensTotal;

    /// <summary>Sequences that finished on eos, length budget, cancellation, or a fault since the scheduler opened.</summary>
    public long FinishedEos;
    public long FinishedLength;
    public long FinishedCanceled;
    public long FinishedFailed;

    /// <summary>Decode sequences currently advancing in steps — sampled at each step boundary by observers.</summary>
    public int ActiveDecodingSequences;

    /// <summary>All live sequences (prefilling and decoding) as of the last completed step boundary.</summary>
    public int ActiveSequenceCount;

    internal SchedulerStats()
    {
    }
}
