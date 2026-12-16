namespace LucidTensor.UI.Playback.Operations;

internal sealed class MultiplyElementsPresentation() : OperationPresentation(
    "MultiplyElements",
    "Produto elemento a elemento",
    "Produto",
    "⊙",
    "p",
    (operation, cell) => CellCalculations.Elementwise(operation, cell, "×"))
{
    public override string DisplayName(bool repeated) => repeated ? "Quadrado" : base.DisplayName(repeated);
    public override string ResultName(bool repeated) => repeated ? "Quadrado" : base.ResultName(repeated);
    public override string Glyph(bool repeated) => repeated ? "x²" : base.Glyph(repeated);

    public override string Expression(IReadOnlyList<string> operands, bool repeated)
        => repeated ? $@"\left({operands[0]}\right)^2" : $@"\left({operands[0]}\odot {operands[1]}\right)";

    public override string LocalDerivative(DerivativeContext context)
    {
        if (context.ScalarOperands)
            return context.Repeated ? $"{context.PartialA}=2{context.A}"
                : $@"{context.PartialA}={context.B} \quad {context.PartialB}={context.A}";

        return context.Differential(context.Repeated
            ? $@"2{context.A}\odot {context.DeltaA}"
            : $@"{context.DeltaA}\odot {context.B}+{context.A}\odot {context.DeltaB}");
    }

    public override string GradientRule(DerivativeContext context)
    {
        if (context.Repeated)
            return $@"{context.GradientA}={context.Incoming}\odot (2{context.A})";

        var left = context.Reduce(0, $@"{context.Incoming}\odot {context.B}");
        var right = context.Reduce(1, $@"{context.Incoming}\odot {context.A}");

        return $@"{context.GradientA}={left}\qquad {context.GradientB}={right}";
    }
}
