using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.Playback.Explanation;

internal static class TensorEquations
{
    public static string Describe(
        TensorViewModel output,
        IReadOnlyList<TensorViewModel> inputs,
        OperationCatalog operations)
    {
        string Symbol(TensorSnapshot tensor) => inputs.First(input => input.Snapshot == tensor).MathSymbol;
        var expression = Expression(output.Snapshot, Symbol, operations);

        return $"{output.MathSymbol} = {expression}";
    }

    public static string Expression(TensorSnapshot tensor, Func<TensorSnapshot, string> symbol, OperationCatalog operations)
    {
        if (tensor.Creator is not { } creator)
            return symbol(tensor);

        var operands = creator.Inputs.Select(symbol).ToArray();
        var repeated = creator.Inputs.Count == 2 && creator.Inputs[0] == creator.Inputs[1];

        return operations[creator.Name].Expression(operands, repeated, creator);
    }
}
