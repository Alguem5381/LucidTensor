using LucidTensor.Core;
using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

internal sealed class SoftmaxPresentation() : OperationPresentation("Softmax", "Softmax", "Probabilidades", "σ", "p")
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated, OperationOptions options)
        => $@"\operatorname{{softmax}}_{{{options.Axis}}}\left({operands[0]}\right)";

    public override string LocalDerivative(DerivativeContext context)
        => $@"\frac{{\partial \left({context.Output}\right)_i}}{{\partial \left({context.A}\right)_j}}=\left({context.Output}\right)_i\left(\delta_{{ij}}-\left({context.Output}\right)_j\right)";

    public override string GradientRule(DerivativeContext context)
        => $@"\left({context.GradientA}\right)_i=\left({context.Output}\right)_i\left(\left({context.Incoming}\right)_i-\sum_k \left({context.Incoming}\right)_k \left({context.Output}\right)_k\right)";

    public override string LocalDerivativeDescription(DerivativeContext context)
        => "Cada probabilidade depende das outras classes do mesmo grupo. δ vale 1 quando i = j e 0 nos demais casos; a soma percorre as classes da dimensão escolhida.";

    public override bool CanAnimate(OperationViewModel operation) => true;

    public override OperationFrame Describe(OperationViewModel operation, int cell)
    {
        var input = operation.Inputs[0];
        var axis = operation.Output.Snapshot.Creator!.Options.Axis;
        var stride = input.Snapshot.Shape.Skip(axis + 1).Aggregate(1, (product, size) => product * size);
        var classes = input.Snapshot.Shape[axis];
        var start = cell / (classes * stride) * classes * stride + cell % stride;
        var indices = Enumerable.Range(0, classes).Select(item => start + item * stride).ToArray();
        var current = MathNotation.Address(input, cell);
        var maximum = indices.Max(index => input.Snapshot.Data[index]);
        var denominator = string.Join("+", indices.Take(8).Select(index =>
            $@"e^{{({MathNotation.Number(input.Snapshot.Data[index])})-({MathNotation.Number(maximum)})}}"));

        return new OperationFrame("", "", indices.Select(index => new CellFocus(input.Id, index)).ToArray(),
            $@"{MathNotation.Address(operation.Output, cell)}=\frac{{e^{{{current}-m}}}}{{\sum_k e^{{\left({input.MathSymbol}\right)_k-m}}}},\quad m=\max_k \left({input.MathSymbol}\right)_k",
            $@"\frac{{e^{{({MathNotation.Number(input.Snapshot.Data[cell])})-({MathNotation.Number(maximum)})}}}}{{{denominator}{(classes > 8 ? @"+\cdots" : "")}}}");
    }
}
