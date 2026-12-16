namespace LucidTensor.UI.Playback.Operations;

internal sealed class TransposePresentation() : OperationPresentation(
    "Transpose", "Transposição", "Matriz transposta", "ᵀ", "t", CellCalculations.Transpose)
{
    public override bool UsesExpressionAsSymbol => true;

    public override string Expression(IReadOnlyList<string> operands, bool repeated) => $@"\left({operands[0]}\right)^T";

    public override string LocalDerivative(DerivativeContext context) => context.Differential($"({context.DeltaA})^T");

    public override string GradientRule(DerivativeContext context) => $@"{context.GradientA}=\left({context.Incoming}\right)^{{T}}";
}
