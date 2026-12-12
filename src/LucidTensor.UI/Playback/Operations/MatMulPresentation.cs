using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

internal sealed class MatMulPresentation() : OperationPresentation(
    "MatMul", "Multiplicação matricial", "Produto matricial", "×", "p", CellCalculations.MatMul)
{
    private const int DimensionLimit = 8;

    public override string Expression(IReadOnlyList<string> operands, bool repeated)
        => $@"\left({operands[0]}{operands[1]}\right)";

    public override string LocalDerivative(DerivativeContext context)
        => context.Differential($"({context.DeltaA}){context.B}+{context.A}({context.DeltaB})");

    public override string GradientRule(DerivativeContext context)
        => context.Repeated
            ? $"{context.GradientA}={context.Incoming}{context.A}^{{T}}+{context.A}^{{T}}{context.Incoming}"
            : $@"{context.GradientA}={context.Incoming}{context.B}^{{T}}\qquad {context.GradientB}={context.A}^{{T}}{context.Incoming}";

    public override bool CanAnimate(OperationViewModel operation)
        => operation.Inputs.All(input => input.Rows <= DimensionLimit && input.Columns <= DimensionLimit);

    protected override string AnimationUnavailable
        => $"Matrizes com dimensão maior que {DimensionLimit}: animação por célula desativada.";
}
