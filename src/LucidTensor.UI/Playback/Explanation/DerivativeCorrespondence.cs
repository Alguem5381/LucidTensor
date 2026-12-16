using LucidTensor.Core;
using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.Playback.Explanation;

// Reconstruct expressions from captured local calculations, stopping at their original operands and incoming gradient.
internal static class DerivativeCorrespondence
{
    public static void Describe(
        BackwardStepSnapshot step,
        IReadOnlyList<OperationViewModel> calculations,
        Func<TensorSnapshot, string> symbol,
        Func<TensorSnapshot, string> name,
        OperationCatalog operations)
    {
        var local = step.Calculations.ToHashSet();
        var contributions = step.Contributions.ToArray();
        var dependencies = contributions.Select(contribution => GraphTraversal.Traverse(contribution.Gradient,
            tensor => local.Contains(tensor) ? tensor.Creator?.Inputs ?? [] : []).ToHashSet()).ToArray();

        foreach (var calculation in calculations)
        {
            var active = calculation.Output.Snapshot;
            var expressions = new List<string>();
            var targets = Enumerable.Range(0, contributions.Length).Where(index =>
                calculation.ContributionIndex is { } slot ? contributions[index].InputIndex == slot
                    : dependencies[index].Contains(active)).ToArray();

            for (var index = 0; index < contributions.Length; index++)
                expressions.Add(ContributionSymbol(index) + "=" + Expand(contributions[index].Gradient, active, targets.Contains(index)));

            for (var index = 0; index < contributions.Length; index++)
            {
                var contribution = contributions[index];

                if (contribution.PreviousGradient is not { } previous)
                    continue;

                var prior = Array.FindIndex(contributions, item => item.Gradient == previous);
                var previousExpression = prior >= 0 ? ContributionSymbol(prior)
                    : $@"\left({MathNotation.Gradient(symbol(contribution.Input))}\right)_{{\mathrm{{anterior}}}}";
                var sum = $"{previousExpression}+{ContributionSymbol(index)}";

                if (active == contribution.AccumulatedGradient)
                    sum = $@"\left[{sum}\right]";

                expressions.Add($"{MathNotation.Gradient(symbol(contribution.Input))}={sum}");
            }

            calculation.DerivativeExpressions = expressions;
            var accumulating = contributions.Any(contribution => contribution.PreviousGradient is not null &&
                contribution.AccumulatedGradient == active);
            var destinations = targets.Select(index =>
                $"{contributions[index].InputIndex + 1} ({name(contributions[index].Input)})");
            calculation.DerivativeRole = accumulating
                ? "Somamos as contribuições recebidas pelo mesmo tensor. A soma em foco está entre colchetes."
                : targets.Length > 0
                    ? $"Este cálculo compõe a contribuição da entrada {string.Join(" e ", destinations)}. " +
                      "O trecho em foco está entre colchetes."
                    : "Este cálculo pertence à regra geral, mas não contribui para os gradientes solicitados neste passo.";
        }

        string ContributionSymbol(int index)
            => $"c_{{{symbol(step.Output)},{contributions[index].InputIndex + 1}}}";

        string Expand(TensorSnapshot tensor, TensorSnapshot active, bool highlight)
        {
            var expression = local.Contains(tensor) && tensor.Creator is not null
                ? TensorEquations.Expression(tensor, input => Expand(input, active, highlight), operations)
                : symbol(tensor);

            return highlight && tensor == active ? $@"\left[{expression}\right]" : expression;
        }
    }
}
