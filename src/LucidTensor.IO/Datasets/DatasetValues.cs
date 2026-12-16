using System.Globalization;

namespace LucidTensor.IO.Datasets;

/// <summary>Applies field substitutions and converts finite numeric values using an explicit decimal separator.</summary>
public static class DatasetValues
{
    public static string? Transform(string? value, IReadOnlyDictionary<string, string>? replacements)
    {
        if (string.IsNullOrWhiteSpace(value))
            value = null;

        return replacements?.TryGetValue(value ?? "", out var replacement) == true ? replacement : value;
    }

    public static bool TryNumber(string? text, char decimalSeparator, out float number)
    {
        var normalized = decimalSeparator == ',' ? text?.Replace(',', '.') : text;

        return float.TryParse(normalized, NumberStyles.Float, CultureInfo.InvariantCulture, out number) && float.IsFinite(number);
    }
}
