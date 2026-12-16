using LucidTensor.Core;
using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Explanation;

internal static class GradientGoals
{
    public static IEnumerable<GradientGoalViewModel> Build(
        TrainingSnapshot training,
        IReadOnlyDictionary<TensorSnapshot, TensorViewModel> values)
    {
        var ordered = GraphTraversal.Traverse(training.Root, tensor => tensor.Creator?.Inputs ?? []).ToArray();

        foreach (var update in training.Updates)
        {
            var reachesParameter = new Dictionary<TensorSnapshot, bool>();

            foreach (var tensor in ordered)
                reachesParameter[tensor] =
                    tensor == update.Before || (tensor.Creator?.Inputs.Any(input => reachesParameter[input]) ?? false);

            var required = ordered
                .Where(tensor => tensor != update.Before && reachesParameter[tensor])
                .Select(tensor => values[tensor])
                .ToHashSet();

            var paths = Paths(training.Root, update.Before, reachesParameter)
                .Take(3)
                .ToArray();

            var parameter = values[update.Before];

            var target = Fraction("L", parameter.MathSymbol);

            string Chain(TensorViewModel? active = null)
            {
                if (paths.Length > 2)
                {
                    var chain = target + @" = \sum_{p\in\mathcal{P}}\prod_{(u,v)\in p}\frac{\partial u}{\partial v}";

                    if (active?.Snapshot.Creator is not { } operation)
                        return chain;

                    var factors = operation.Inputs.Distinct().Where(input => reachesParameter[input])
                        .Select(input => Fraction(active.MathSymbol, values[input].MathSymbol));

                    return chain + string.Concat(factors.Select(factor => $@"\qquad \left[ {factor} \right]"));
                }

                var lines = new List<string>();

                foreach (var path in paths)
                {
                    for (var index = 0; index < path.Count - 1; index++)
                    {
                        var parent = values[path[index]];
                        var child = values[path[index + 1]];
                        var factor = Fraction(parent.MathSymbol, child.MathSymbol);

                        if (parent == active)
                            factor = $@"\left[ {factor} \right]";

                        var prefix = lines.Count == 0 ? target + " = " : index == 0 ? "+ " : @"\cdot ";
                        lines.Add(prefix + factor);
                    }
                }

                return string.Join(" ", lines);
            }

            var chain = Chain();
            var highlighted = required.ToDictionary(output => output, output => Chain(output));
            yield return new GradientGoalViewModel(parameter, required, chain, highlighted);
        }
    }

    private static string Fraction(string numerator, string denominator)
        => $@"\frac{{\partial {numerator}}}{{\partial {denominator}}}";

    // A visit-once traversal would lose alternative paths through shared nodes.
    private static IEnumerable<IReadOnlyList<TensorSnapshot>> Paths(
        TensorSnapshot current,
        TensorSnapshot target,
        IReadOnlyDictionary<TensorSnapshot, bool> reachesParameter)
    {
        if (current == target)
        {
            yield return [current];
            yield break;
        }

        // Repeated operand slots share an edge here: its Jacobian already includes both contributions.
        foreach (var child in current.Creator?.Inputs.Distinct() ?? [])
        {
            if (!reachesParameter[child])
                continue;

            foreach (var path in Paths(child, target, reachesParameter))
                yield return [current, .. path];
        }
    }
}
