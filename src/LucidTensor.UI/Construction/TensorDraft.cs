using System.Globalization;

using LucidTensor.Core;

namespace LucidTensor.UI.Construction;

internal static class TensorDraft
{
    public static int[] ParseShape(string text)
    {
        var parts = text.Split([' ', 'x', '×', ',', ';'], StringSplitOptions.RemoveEmptyEntries);
        var shape = new int[parts.Length];

        for (var index = 0; index < parts.Length; index++)
            if (!int.TryParse(parts[index], out shape[index]) || shape[index] <= 0)
                throw new ArgumentException("Use dimensões inteiras positivas. Deixe o formato vazio para um escalar.");

        if (shape.Length > 2)
            throw new ArgumentException("Este editor representa escalares, vetores e matrizes. Use até duas dimensões.");

        return shape;
    }

    public static Tensor Create(string shapeText, string valuesText, TensorInitializer initializer)
    {
        var shape = ParseShape(shapeText);
        var count = 1;

        foreach (var dimension in shape)
        {
            if ((long)count * dimension > 1_000_000)
                throw new ArgumentException("Use até um milhão de elementos por tensor.");

            count *= dimension;
        }

        var values = initializer.NeedsValues ? ParseValues(valuesText) : [];

        return new Tensor(shape, initializer.Create(shape, values));
    }

    private static float[] ParseValues(string text)
    {
        var parts = text.Split([' ', ';', '\r', '\n', '\t'], StringSplitOptions.RemoveEmptyEntries);
        var values = new float[parts.Length];

        for (var index = 0; index < parts.Length; index++)
            if (!float.TryParse(parts[index].Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture,
                    out values[index]) || !float.IsFinite(values[index]))
                throw new ArgumentException($"O valor «{parts[index]}» não é um número finito.");

        return values;
    }
}
