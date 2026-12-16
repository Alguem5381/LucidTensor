using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

internal sealed class DivideGradientPresentation() : OperationPresentation(
    "DivideGradient", "Contribuição do denominador", "Contribuição do denominador", "÷")
{
    public override string Expression(IReadOnlyList<string> operands, bool repeated)
        => $@"-\frac{{{operands[0]}\odot {operands[1]}}}{{{operands[2]}^2}}";

    public override bool CanAnimate(OperationViewModel operation) => true;

    public override OperationFrame Describe(OperationViewModel operation, int cell)
    {
        var indices = operation.Inputs.Select(input => input.Snapshot.Data.Count == 1 ? 0 : cell).ToArray();
        var symbols = operation.Inputs.Select((input, index) => MathNotation.Address(input, indices[index])).ToArray();
        var values = operation.Inputs.Select((input, index) =>
            $"({MathNotation.Number(input.Snapshot.Data[indices[index]])})").ToArray();

        return new OperationFrame("", "",
            operation.Inputs.Select((input, index) => new CellFocus(input.Id, indices[index])).ToArray(),
            $@"{MathNotation.Address(operation.Output, cell)}=-\frac{{{symbols[0]}\,{symbols[1]}}}{{{symbols[2]}^2}}",
            $@"-\frac{{{values[0]}\times {values[1]}}}{{{values[2]}^2}}");
    }
}
