using System.Globalization;

using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Explanation;

internal static class MathNotation
{
    public static string Number(double value)
    {
        var text = value.ToString("G4", CultureInfo.InvariantCulture);
        var parts = text.Split('E');

        return parts.Length == 1
            ? text
            : $@"{parts[0]}\times 10^{{{int.Parse(parts[1], CultureInfo.InvariantCulture)}}}";
    }

    public static string Text(string text)
        => @"\text{" +
           text.Replace("\\", " ")
               .Replace("{", "(")
               .Replace("}", ")")
               .Replace("_", @"\_")
               .Replace("%", @"\%")
               .Replace("&", @"\&")
               .Replace("#", @"\#") +
           "}";

    public static string Gradient(string symbol) => $@"\frac{{\partial L}}{{\partial {symbol}}}";

    public static string Address(TensorViewModel tensor, int index)
        => tensor.Snapshot.Shape.Count switch
        {
            0 => tensor.MathSymbol,
            1 => $@"\left({tensor.MathSymbol}\right)_{{{index + 1}}}",
            _ => $@"\left({tensor.MathSymbol}\right)_{{{index / tensor.Columns + 1},{index % tensor.Columns + 1}}}"
        };

    public static string Value(TensorSnapshot tensor)
    {
        if (tensor.Shape.Count == 0)
            return Number(tensor.Data[0]);

        var rows = tensor.Shape.Count == 2 ? tensor.Shape[0] : 1;
        var columns = tensor.Shape[^1];
        var lines = new List<string>();

        for (var row = 0; row < Math.Min(rows, 3); row++)
        {
            var values = Enumerable
                .Range(0, Math.Min(columns, 3))
                .Select(column => Number(tensor.Data[row * columns + column]))
                .ToList();

            if (columns > 3)
                values.Add(@"\cdots");

            lines.Add(string.Join(" & ", values));
        }

        if (rows > 3)
            lines.Add(string.Join(
                    " & ",
                    Enumerable.Repeat(
                        @"\vdots",
                        Math.Min(columns, 3) + (columns > 3 ? 1 : 0)
                    )
                )
            );

        return @"\begin{pmatrix}" + string.Join(@" \\ ", lines) + @"\end{pmatrix}";
    }
}
