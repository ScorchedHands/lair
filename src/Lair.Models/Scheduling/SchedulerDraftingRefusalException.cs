namespace Lair.Models.Scheduling;

/// <summary>
/// Raised when a drafted submission is refused before it becomes a pipeline: the drafting seam this scheduler carries cannot serve the
/// posture that was asked for, and running some other posture behind it would change what the sequence's sampler saw. Each refusal names
/// what blocked — batched window verification (its scratch blocks sit outside this scheduler's reservations, which is also why that posture stays
/// no-capture until such headroom exists) or an absent draft head; logprob capture on a sequential lane rides the drafted run's own authority instead. Nothing is admitted,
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
