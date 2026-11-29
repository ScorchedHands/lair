namespace Lair.Models.Scheduling;

/// <summary>
/// Raised when a drafted submission is refused before it becomes a pipeline: the drafting seam this scheduler carries cannot serve the
/// posture that was asked for, and running some other posture behind it would change what the sequence's sampler saw. Each refusal names
/// what blocked — logprob capture (its per-token captures come from this control plane's own sampling step, which a drafted run replaces),
/// batched window verification (its scratch blocks sit outside this scheduler's reservations), or an absent draft head. Nothing is admitted,
    /// reserved, tallied, or advanced by a refused submission: the refusal lands before any admission slot is taken, exactly as the concurrency
/// and capacity refusals land before they take one. The scheduler keeps running; only that submission fails.
/// </summary>
public sealed class SchedulerDraftingRefusalException : Exception
{
    public SchedulerDraftingRefusalException(string reason, string? modelName = null)
        : base(reason is null ? "drafting was refused for this submission." : reason)
    {
        ModelName = modelName;
    }

    /// <summary>The model this scheduler serves, when its construction named one: every refusal then names it alongside what blocked.</summary>
    public string? ModelName { get; }
}
