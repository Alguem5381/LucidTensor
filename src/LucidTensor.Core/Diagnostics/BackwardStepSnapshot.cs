namespace LucidTensor.Core.Diagnostics;

/// <summary>One differentiation rule application, in backward execution order.</summary>
/// <param name="Output">The forward result whose creating operation was differentiated.</param>
/// <param name="IncomingGradient">The gradient passed to that rule.</param>
/// <param name="Calculations">The tensor calculations performed by the rule and its contribution accumulation, in execution order.</param>
/// <param name="Contributions">Contributions to gradient-tracking operands in operand order.</param>
/// <remarks>Leaf gradient accumulation across separate backward calls is not included.</remarks>
public sealed record BackwardStepSnapshot(
    TensorSnapshot Output,
    TensorSnapshot IncomingGradient,
    IReadOnlyList<TensorSnapshot> Calculations,
    IReadOnlyList<GradientContributionSnapshot> Contributions);
