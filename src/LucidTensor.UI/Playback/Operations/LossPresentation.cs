using LucidTensor.Core;
using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

internal sealed class LossPresentation(
    string name,
    string displayName,
    Func<IReadOnlyList<string>, OperationOptions, int, string> expression,
    Func<DerivativeContext, string>? localGradient = null,
    bool elementwise = false,
    bool classReduction = false) : OperationPresentation(name, displayName, displayName, localGradient is null ? "∂" : "L", "l")
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated, OperationSnapshot operation)
        => expression(operands, operation.Options, ReductionCount(operation));

    private int ReductionCount(OperationSnapshot operation)
        => classReduction ? operation.Inputs[0].Data.Count / operation.Inputs[0].Shape[operation.Options.Axis]
            : operation.Inputs[0].Data.Count;

    public override string LocalDerivative(DerivativeContext context)
        => localGradient is null ? "" : $@"\frac{{\partial {context.Output}}}{{\partial \left({context.A}\right)_i}}={localGradient(context)}";

    public override string GradientRule(DerivativeContext context)
        => localGradient is null ? "" : $@"\left({context.GradientA}\right)_i={context.Incoming}\left({localGradient(context)}\right)";

    public override string LocalDerivativeDescription(DerivativeContext context)
        => Name == "CrossEntropy"
            ? $"A derivada corresponde a um valor previsto. A média é calculada sobre {context.Groups} grupo(s) de classes."
            : $"A derivada corresponde a um valor previsto. A média é calculada sobre {context.Elements} elemento(s).";

    public override IReadOnlyList<string> CalculationDetails(OperationViewModel operation, int cell)
    {
        if (Name == "HuberLoss")
        {
            var delta = MathNotation.Number(operation.Output.Snapshot.Creator!.Options.Delta);

            return [$@"\operatorname{{Huber}}_{{{delta}}}(d)=\begin{{cases}}\frac{{1}}{{2}}d^2&|d|\leq {delta}\\{delta}(|d|-\frac{{{delta}}}{{2}})&|d|>{delta}\end{{cases}}"];
        }

        return [];
    }

    public override bool CanAnimate(OperationViewModel operation) => true;

    public override OperationFrame Describe(OperationViewModel operation, int cell)
    {
        var source = operation.Output.Snapshot.Creator!;
        var options = source.Options;
        var reductionCount = ReductionCount(source);
        var operands = operation.Inputs.Select(input => elementwise ? MathNotation.Address(input, cell) : input.MathSymbol).ToArray();
        var numbers = operation.Inputs.Select(input => elementwise
            ? MathNotation.Number(input.Snapshot.Data[cell]) : MathNotation.Value(input.Snapshot)).ToArray();
        var focus = operation.Inputs.Select(input => elementwise
            ? new CellFocus(input.Id, cell) : new CellFocus(input.Id, All: true)).ToArray();
        var component = operation.Output.Snapshot.Data.Count > 1 && !elementwise
            ? operation.Output.Snapshot.Shape.Count == 1 ? $"_{{{cell + 1}}}"
                : $"_{{{cell / operation.Output.Columns + 1},{cell % operation.Output.Columns + 1}}}"
            : "";
        var formula = expression(operands, options, reductionCount);
        var substitution = expression(numbers, options, reductionCount);

        if (component.Length > 0)
        {
            formula = $@"\left({formula}\right){component}";
            substitution = $@"\left({substitution}\right){component}";
        }

        return new OperationFrame("", "", focus,
            $"{MathNotation.Address(operation.Output, cell)}={formula}", substitution);
    }
}
