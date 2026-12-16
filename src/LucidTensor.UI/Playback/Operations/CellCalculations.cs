using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

// Selection and substitution are shared by operations with the same calculation pattern.
internal static class CellCalculations
{
    public static OperationFrame Elementwise(OperationViewModel operation, int index, string symbol)
    {
        var left = operation.Inputs[0];
        var right = operation.Inputs[1];

        var leftIndex = left.Snapshot.Data.Count == 1
            ? 0
            : index;

        var rightIndex = right.Snapshot.Data.Count == 1
            ? 0
            : index;

        return new OperationFrame(
            Expression: $"{Address(operation.Output, index)} = " +
                        $"{Address(left, leftIndex)} " +
                        $"{symbol} " +
                        $"{Address(right, rightIndex)}",
            Substitution: $"({left.Snapshot.Data[leftIndex]:G4}) " +
                          $"{symbol} " +
                          $"({right.Snapshot.Data[rightIndex]:G4})",
            Focus:
            [
                new CellFocus(left.Id, leftIndex),
                new CellFocus(right.Id, rightIndex)
            ],
            FormulaLatex: $"{MathNotation.Address(operation.Output, index)} = " +
                          BinaryFormula(
                              MathNotation.Address(left, leftIndex),
                              MathNotation.Address(right, rightIndex),
                              symbol
                          ),
            SubstitutionLatex: BinaryFormula(
                $"({MathNotation.Number(left.Snapshot.Data[leftIndex])})",
                $"({MathNotation.Number(right.Snapshot.Data[rightIndex])})",
                symbol)
        );
    }

    public static OperationFrame MatMul(OperationViewModel operation, int index)
    {
        var left = operation.Inputs[0];
        var right = operation.Inputs[1];

        var row = index / operation.Output.Columns;
        var column = index % operation.Output.Columns;

        var terms = Enumerable
            .Range(0, left.Columns)
            .Select(k => $"({left.Snapshot.Data[row * left.Columns + k]:G4} " +
                         $"× " +
                         $"{right.Snapshot.Data[k * right.Columns + column]:G4})"
            );

        return new OperationFrame(
            Expression: $"{Address(operation.Output, index)} = " +
                        $"Σₖ {left.Name}[{row + 1},k] " +
                        $"× " +
                        $"{right.Name}[k,{column + 1}]",
            Substitution: string.Join(" + ", terms),
            Focus:
            [
                new CellFocus(left.Id, Row: row),
                new CellFocus(right.Id, Column: column)
            ],
            FormulaLatex:
            $@"{MathNotation.Address(operation.Output, index)} = \sum_{{k=1}}^{{{left.Columns}}} \left({left.MathSymbol}\right)_{{{row + 1},k}}\left({right.MathSymbol}\right)_{{k,{column + 1}}}",
            SubstitutionLatex: string.Join(" + ", Enumerable
                .Range(0, left.Columns)
                .Select(k =>
                    $@"({MathNotation.Number(left.Snapshot.Data[row * left.Columns + k])})\times " +
                    $"({MathNotation.Number(right.Snapshot.Data[k * right.Columns + column])})"
                )
            )
        );
    }

    public static OperationFrame CopyElement(OperationViewModel operation, int index)
    {
        var input = operation.Inputs[0];

        var inputIndex = input.Snapshot.Data.Count == 1
            ? 0
            : index;

        return new OperationFrame(
            Expression: $"{Address(operation.Output, index)} ← {Address(input, inputIndex)}",
            Substitution: $"{input.Snapshot.Data[inputIndex]:G4}",
            Focus: [new CellFocus(input.Id, inputIndex)],
            FormulaLatex: $"{MathNotation.Address(operation.Output, index)} " +
                          $@"\leftarrow {MathNotation.Address(input, inputIndex)}",
            SubstitutionLatex: MathNotation.Number(input.Snapshot.Data[inputIndex]));
    }

    public static OperationFrame Sum(OperationViewModel operation, int index)
    {
        var input = operation.Inputs[0];
        var terms = string.Join(" + ", input.Snapshot.Data.Take(8).Select(value => $"({value:G4})"));

        if (input.Snapshot.Data.Count > 8)
            terms += " + …";

        return new OperationFrame(
            Expression: $"{operation.Output.Name} = Σ elementos de {input.Name}",
            Substitution: terms,
            Focus: [new CellFocus(input.Id, All: true)],
            FormulaLatex: $@"{operation.Output.MathSymbol} = \operatorname{{sum}}\left({input.MathSymbol}\right)",
            SubstitutionLatex:
            string.Join(
                " + ",
                input.Snapshot.Data
                    .Take(8)
                    .Select(value =>
                        $"({MathNotation.Number(value)})")) + (input.Snapshot.Data.Count > 8 ? @"+\cdots" : ""));
    }

    public static OperationFrame Mean(OperationViewModel operation, int index)
    {
        var sum = Sum(operation, index);
        var input = operation.Inputs[0];
        var count = input.Snapshot.Data.Count;

        return sum with
        {
            Expression = $"{operation.Output.Name} = (Σ elementos de {input.Name}) / {count}",
            Substitution = $"({sum.Substitution}) / {count}",
            FormulaLatex = $@"{operation.Output.MathSymbol}=\frac{{\operatorname{{sum}}\left({input.MathSymbol}\right)}}{{{count}}}",
            SubstitutionLatex = $@"\frac{{{sum.SubstitutionLatex}}}{{{count}}}"
        };
    }

    public static OperationFrame Transpose(OperationViewModel operation, int index)
    {
        var input = operation.Inputs[0];

        var row = index / operation.Output.Columns;
        var column = index % operation.Output.Columns;
        var inputIndex = column * input.Columns + row;

        return new OperationFrame(
            Expression: $"{Address(operation.Output, index)} = {Address(input, inputIndex)}",
            Substitution: $"{input.Snapshot.Data[inputIndex]:G4}",
            Focus: [new CellFocus(input.Id, inputIndex)],
            FormulaLatex:
            $@"{MathNotation.Address(operation.Output, index)} \leftarrow {MathNotation.Address(input, inputIndex)}",
            SubstitutionLatex: MathNotation.Number(input.Snapshot.Data[inputIndex]));
    }

    public static OperationFrame SgdUpdate(OperationViewModel operation, int index)
    {
        var before = operation.Inputs[0];
        var gradient = operation.Inputs[1];

        return new OperationFrame(
            Expression: $"{Address(operation.Output, index)} = " +
                        $"{Address(before, index)} − " +
                        $"η × " +
                        $"{Address(gradient, index)}",
            Substitution: $"({before.Snapshot.Data[index]:G4}) − " +
                          $"({operation.LearningRate:G4}) × " +
                          $"({gradient.Snapshot.Data[index]:G4})",
            Focus:
            [
                new CellFocus(before.Id, index),
                new CellFocus(gradient.Id, index)
            ],
            FormulaLatex: $"{MathNotation.Address(operation.Output, index)}=" +
                          $"{MathNotation.Address(before, index)}-" +
                          $@"\eta\," +
                          $"{MathNotation.Address(gradient, index)}",
            SubstitutionLatex: $"({MathNotation.Number(before.Snapshot.Data[index])})- " +
                               $@"({MathNotation.Number(operation.LearningRate)})\times " +
                               $"({MathNotation.Number(gradient.Snapshot.Data[index])})");
    }

    private static string BinaryFormula(string left, string right, string symbol)
        => symbol switch
        {
            "÷" => $@"\frac{{{left}}}{{{right}}}",
            "×" => $@"{left}\times {right}",
            "−" => $"{left} - {right}",
            _ => $"{left} {symbol} {right}"
        };

    private static string Address(TensorViewModel tensor, int index)
        => tensor.Snapshot.Shape.Count switch
        {
            0 => tensor.Name,
            1 => $"{tensor.Name}[{index + 1}]",
            _ => $"{tensor.Name}[{index / tensor.Columns + 1},{index % tensor.Columns + 1}]"
        };
}
