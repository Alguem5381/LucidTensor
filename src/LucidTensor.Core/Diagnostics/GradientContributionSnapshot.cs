namespace LucidTensor.Core.Diagnostics;

/// <summary>A contribution to one operand's gradient during a backward step.</summary>
/// <param name="InputIndex">The zero-based operand position, preserving repeated operands.</param>
/// <param name="Input">The forward operand receiving the contribution.</param>
/// <param name="Gradient">The contribution returned by the operation's differentiation rule.</param>
/// <param name="PreviousGradient">The gradient already received during this backward call, or null for the first contribution.</param>
/// <param name="AccumulatedGradient">The gradient after adding this contribution.</param>
public sealed record GradientContributionSnapshot(
    int InputIndex,
    TensorSnapshot Input,
    TensorSnapshot Gradient,
    TensorSnapshot? PreviousGradient,
    TensorSnapshot AccumulatedGradient);
