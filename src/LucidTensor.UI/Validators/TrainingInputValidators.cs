using System.ComponentModel.DataAnnotations;
using System.Globalization;

namespace LucidTensor.UI.Validators;

internal sealed class FiniteNumberAttribute : ValidationAttribute
{
    public bool Positive { get; set; }

    public FiniteNumberAttribute() => ErrorMessage = "Digite um número válido.";

    public override bool IsValid(object? value)
        => value is string text && TryParse(text, out var number) && (!Positive || number > 0);

    internal static bool TryParse(string text, out float number)
        => float.TryParse(text.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out number)
           && float.IsFinite(number);
}

internal sealed class PositiveIntegerAttribute : ValidationAttribute
{
    public PositiveIntegerAttribute() => ErrorMessage = "Digite um número inteiro maior que zero.";

    public override bool IsValid(object? value)
        => value is string text && int.TryParse(text, out var number) && number > 0;
}
