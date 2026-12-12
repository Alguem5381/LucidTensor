namespace LucidTensor.Core;

/// <summary>Immutable options captured with operations that have configurable behavior.</summary>
/// <param name="Axis">The zero-based class dimension; negative values count from the final dimension.</param>
/// <param name="NegativeSlope">The slope of Leaky ReLU for negative inputs.</param>
/// <param name="Delta">The positive transition point of the Huber loss.</param>
public sealed record OperationOptions(int Axis = -1, float NegativeSlope = .01f, float Delta = 1f)
{
    /// <summary>The shared immutable defaults for operations without explicit options.</summary>
    public static OperationOptions Default { get; } = new();
}
