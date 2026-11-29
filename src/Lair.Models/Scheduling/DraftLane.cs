using Lair.Sampling.Drafting;

namespace Lair.Models.Scheduling;

/// <summary>
/// How a host-supplied drafted lane verifies its proposal windows inside this scheduler. Only one posture is carried here: every
/// authoritative token of an accepted window gets its own ordinary decode forward through the model's single-sequence seam, which is
/// what keeps a drafted pipeline's appends position-for-position identical to the same sequence stepping undrafted. Batched
/// verification — one wider forward over a whole window against scratch KV — has its own engine seam but no scheduler lane in this
/// build: its scratch blocks are transient and sit outside the lifetime reservations this control plane admits sequences with, so an
/// ask for it here is refused by name instead of being run behind the sequential path or approximated with extra forwards.
/// </summary>
internal enum DraftVerifyPosture
{
    /// <summary>One ordinary decode forward per authoritative token — what a <see cref="Lair.Models.Engine.SpeculativeDecoder"/> run advances.</summary>
    SequentialForwards,

    /// <summary>A single wider forward over the whole window against scratch KV. Refused at admission while draft-verify headroom is outside this scheduler's reservation arithmetic.</summary>
    ScratchWindowForward,
}

/// <summary>
/// One submission's drafting lane: the head that proposes and how its windows get verified. Lanes arrive through an internal seam on
/// the scheduler only — no config key, served-model posture, or route selects one — so a request submitted without a lane carries null
/// here and steps exactly as it did before drafted lanes existed. A lane is fixed for the whole run of the pipeline that holds it: its
/// head's proposal cap bounds how wide each boundary may reach, and changing heads mid-run would move what a sequence's sampler saw.
/// </summary>
internal sealed record DraftLane(IDraftHead Head, DraftVerifyPosture Posture)
{
    /// <summary>The one posture this scheduler carries: sequential verify through the drafted run's own forwards.</summary>
    public static DraftLane SequentialDraftLane(IDraftHead head) => new(head, DraftVerifyPosture.SequentialForwards);

    /// <summary>True when this lane asks for batched window verification, which this scheduler refuses rather than approximates.</summary>
    public bool AsksBatchedVerify => Posture == DraftVerifyPosture.ScratchWindowForward;

    /// <summary>The reason a lane is refused at admission: what was asked for and why the drafting seam cannot take it here.</summary>
    internal static string RefusalReason(DraftLane lane, string? modelName)
    {
        ArgumentNullException.ThrowIfNull(lane);

        string subject = modelName is null ? "this scheduler" : $"model '{modelName}'";

        if (lane.AsksBatchedVerify)
        {
            return $"{subject} carries no batched draft-verify lane: verifying a whole window in one forward spends transient scratch " +
                   "blocks that sit outside this scheduler's lifetime reservations and its per-boundary append accounting, so the drafted " +
                   "lane is refused rather than advanced through extra sequential forwards. Batched verification stays reachable through " +
                   "its own engine seam until draft-verify headroom is admitted here.";
        }

        return $"{subject} refuses this drafting lane: no draft head was supplied for it.";
    }
}
