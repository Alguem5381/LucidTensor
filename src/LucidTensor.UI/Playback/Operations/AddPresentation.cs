namespace LucidTensor.UI.Playback.Operations;

internal sealed class AddPresentation() : OperationPresentation(
    "Add", "Soma", "Soma", "+", "s", (operation, cell) => CellCalculations.Elementwise(operation, cell, "+"))
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated)
        => $@"\left({operands[0]}+{operands[1]}\right)";

    public override string LocalDerivative(DerivativeContext context)
    {
        if (context.ScalarOperands)
            return context.Repeated
                ? $"{context.PartialA}=2"
                : $@"{context.PartialA}=1 \quad {context.PartialB}=1";

        return context.Differential($"{context.DeltaA}+{context.DeltaB}");
    }

    public override string GradientRule(DerivativeContext context)
        => context.Repeated
            ? $"{context.GradientA}=2{context.Incoming}"
            : $@"{context.GradientA}={context.Reduce(0, context.Incoming)}\qquad {context.GradientB}={context.Reduce(1, context.Incoming)}";
}
