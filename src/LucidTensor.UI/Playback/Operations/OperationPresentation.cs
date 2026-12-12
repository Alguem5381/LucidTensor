using LucidTensor.Core;
using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

// An operation supplies its visual vocabulary, mathematical explanation and optional cell animation.
// Descriptions read captured values; they never execute tensor calculations.
public class OperationPresentation(
    string name,
    string displayName,
    string resultName,
    string glyph,
    string symbolPrefix = "c",
    Func<OperationViewModel, int, OperationFrame>? animation = null)
{
    public string Name { get; } = name;
    public string SymbolPrefix { get; } = symbolPrefix;
    public virtual bool UsesExpressionAsSymbol => false;

    public virtual string DisplayName(bool repeated) => displayName;
    public virtual string ResultName(bool repeated) => resultName;
    public virtual string Glyph(bool repeated) => glyph;

    public virtual string Expression(IReadOnlyList<string> operands, bool repeated)
        => MathNotation.Text(DisplayName(repeated)) + $@"\left({string.Join(", ", operands)}\right)";

    public virtual string Expression(IReadOnlyList<string> operands, bool repeated, OperationOptions options)
        => Expression(operands, repeated);

    public virtual string Expression(IReadOnlyList<string> operands, bool repeated, OperationSnapshot operation)
        => Expression(operands, repeated, operation.Options);

    public virtual IReadOnlyList<string> CalculationDetails(OperationViewModel operation, int cell) => [];

    // An unknown rule remains absent instead of presenting an invented derivative.
    public virtual string LocalDerivative(DerivativeContext context) => "";
    public virtual string GradientRule(DerivativeContext context) => "";
    public virtual string LocalDerivativeDescription(DerivativeContext context)
        => context.ScalarOperands ? "Derivada local" : "Regra local: d indica uma variação do tensor.";

    public virtual bool CanAnimate(OperationViewModel operation) => animation is not null;
    protected virtual string AnimationUnavailable => "Esta operação ainda não tem animação por célula.";

    public virtual OperationFrame Describe(OperationViewModel operation, int cell)
    {
        if (animation is not null && CanAnimate(operation))
            return animation(operation, cell);

        var operands = string.Join(", ", operation.Inputs.Select(input => input.Name));

        return new OperationFrame($"{operation.Output.Name} = {DisplayName(operation.Repeated)}({operands})",
            AnimationUnavailable, []);
    }
}
