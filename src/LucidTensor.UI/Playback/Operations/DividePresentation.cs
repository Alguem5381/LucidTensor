namespace LucidTensor.UI.Playback.Operations;

internal sealed class DividePresentation() : OperationPresentation(
    "Divide", "Divisão", "Quociente", "÷", "q", (operation, cell) => CellCalculations.Elementwise(operation, cell, "÷"))
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated)
        => $@"\frac{{{operands[0]}}}{{{operands[1]}}}";

    public override string LocalDerivative(DerivativeContext context)
    {
        if (context.ScalarOperands)
            return context.Repeated ? $"{context.PartialA}=0"
                : $@"{context.PartialA}=\frac{{1}}{{{context.B}}} \quad {context.PartialB}=-\frac{{{context.A}}}{{{context.B}^2}}";

        return context.Differential($@"\frac{{{context.DeltaA}}}{{{context.B}}}-\frac{{{context.A}\odot {context.DeltaB}}}{{{context.B}^2}}");
    }

    public override string GradientRule(DerivativeContext context)
    {
        if (context.Repeated)
            return $"{context.GradientA}=0";

        var left = context.Reduce(0, $@"\frac{{{context.Incoming}}}{{{context.B}}}");
        var right = context.Reduce(1, $@"-\frac{{{context.Incoming}\odot {context.A}}}{{{context.B}^2}}");

        return $@"{context.GradientA}={left}\qquad {context.GradientB}={right}";
    }
}
