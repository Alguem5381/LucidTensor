namespace LucidTensor.UI.Playback.Operations;

internal sealed class DotPresentation() : OperationPresentation("Dot", "Produto escalar", "Produto escalar", "·", "p")
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated) => $@"{operands[0]}^T{operands[1]}";

    public override string LocalDerivative(DerivativeContext context)
        => context.Differential($"({context.DeltaA})^T{context.B}+{context.A}^T({context.DeltaB})");

    public override string GradientRule(DerivativeContext context)
        => context.Repeated
            ? $"{context.GradientA}=2{context.Incoming}{context.A}"
            : $@"{context.GradientA}={context.Incoming}{context.B}\qquad {context.GradientB}={context.Incoming}{context.A}";
}
