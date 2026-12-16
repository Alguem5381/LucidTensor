namespace LucidTensor.UI.Playback.Operations;

internal sealed class SumPresentation() : OperationPresentation(
    "Sum", "Soma dos elementos", "Soma dos elementos", "Σ", "S", CellCalculations.Sum)
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated)
        => $@"\operatorname{{sum}}\left({operands[0]}\right)";

    public override string LocalDerivative(DerivativeContext context)
        => context.ScalarOperands
            ? $"{context.PartialA}=1"
            : context.Differential($@"\operatorname{{sum}}({context.DeltaA})");

    public override string GradientRule(DerivativeContext context) => $@"{context.GradientA}=\mathbf{{1}}{context.Incoming}";
}
