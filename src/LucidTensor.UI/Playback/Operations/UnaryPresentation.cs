using LucidTensor.Core;
using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

// Elementwise functions share focus and substitution; each supplies its expression and local slope.
internal sealed class UnaryPresentation(
    string name,
    string displayName,
    string glyph,
    Func<string, OperationOptions, string> expression,
    Func<DerivativeContext, string>? slope = null) : OperationPresentation(name, displayName, displayName, glyph, "a")
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated, OperationOptions options)
        => expression(operands[0], options);

    public override string LocalDerivative(DerivativeContext context)
        => slope is null ? "" : context.ScalarOperands
            ? $"{context.PartialA}={slope(context)}"
            : context.Differential($@"\left({slope(context)}\right)\odot {context.DeltaA}");

    public override string GradientRule(DerivativeContext context)
        => slope is null ? "" : $@"{context.GradientA}={context.Incoming}\odot\left({slope(context)}\right)";

    public override bool CanAnimate(OperationViewModel operation) => true;

    public override OperationFrame Describe(OperationViewModel operation, int cell)
    {
        var input = operation.Inputs[0];
        var options = operation.Output.Snapshot.Creator!.Options;
        var formula = expression(MathNotation.Address(input, cell), options);
        var substitution = expression(MathNotation.Number(input.Snapshot.Data[cell]), options);

        return new OperationFrame("", "", [new CellFocus(input.Id, cell)],
            $"{MathNotation.Address(operation.Output, cell)}={formula}", substitution);
    }
}
