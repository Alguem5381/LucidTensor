using LucidTensor.Core.Diagnostics;

namespace LucidTensor.UI.Playback.Operations;

internal sealed class MeanPresentation() : OperationPresentation(
    "Mean", "Média dos elementos", "Média dos elementos", "μ", "m", CellCalculations.Mean)
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated)
        => $@"\frac{{\operatorname{{sum}}\left({operands[0]}\right)}}{{N}}";

    public override string Expression(IReadOnlyList<string> operands, bool repeated, OperationSnapshot operation)
        => $@"\frac{{\operatorname{{sum}}\left({operands[0]}\right)}}{{{operation.Inputs[0].Data.Count}}}";

    public override string LocalDerivative(DerivativeContext context)
        => context.ScalarOperands ? $"{context.PartialA}=1"
            : context.Differential($@"\frac{{\operatorname{{sum}}({context.DeltaA})}}{{{context.Elements}}}");

    public override string GradientRule(DerivativeContext context)
        => $@"{context.GradientA}=\mathbf{{1}}\frac{{{context.Incoming}}}{{{context.Elements}}}";
}
