using LucidTensor.Core;
using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Layout;
using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.Playback.Graph;

internal sealed class PlaybackGraphBuilder(OperationCatalog operations)
{
    private readonly List<TensorViewModel> _tensors = [];
    private readonly List<PlaybackStep> _steps = [];
    private readonly List<TensorViewModel> _inputs = [];
    private readonly Dictionary<TensorSnapshot, TensorViewModel> _values = [];
    private readonly Dictionary<TensorSnapshot, TensorViewModel> _gradients = [];
    private readonly HashSet<TensorViewModel> _forwardValues = [];
    private readonly List<GradientGoalViewModel> _goals = [];
    private readonly Dictionary<string, int> _symbolCounts = [];

    public static PlaybackGraph FromTraining(TrainingSnapshot snapshot, OperationCatalog? operations = null)
    {
        var builder = new PlaybackGraphBuilder(operations ?? new OperationCatalog());

        builder.AddForward(snapshot);

        builder._goals.AddRange(GradientGoals.Build(snapshot, builder._values));

        builder.AddBackward(snapshot.Root);

        builder.AddUpdates(snapshot);

        return builder.Finish();
    }

    private PlaybackGraph Finish()
    {
        var graph = new PlaybackGraph(
            _tensors.AsReadOnly(),
            _steps.AsReadOnly(),
            _goals.AsReadOnly())
        {
            InitialValues = _inputs.AsReadOnly()
        };

        PlaybackLayout.Arrange(graph);

        return graph;
    }

    private TensorViewModel AddValue(TensorSnapshot snapshot, string? name = null)
    {
        var operation = snapshot.Creator;
        var repeated = operation is { Inputs.Count: 2 } && operation.Inputs[0] == operation.Inputs[1];
        name ??= operation is null ? "Constante" : operations[operation.Name].ResultName(repeated);
        var value = new TensorViewModel(snapshot, name, _tensors.Count + 1);
        var symbol = operation is null ? "c" : operations[operation.Name].SymbolPrefix;
        var count = _symbolCounts.GetValueOrDefault(symbol) + 1;
        _symbolCounts[symbol] = count;
        value.MathSymbol = $"{symbol}_{{{count}}}";

        _tensors.Add(value);

        return value;
    }

    private TensorViewModel Value(TensorSnapshot snapshot)
    {
        if (_values.TryGetValue(snapshot, out var existing))
            return existing;

        var value = AddValue(snapshot);

        value.IsGradient = true;

        _values.Add(snapshot, value);

        return value;
    }

    private void AddForward(TrainingSnapshot training)
    {
        var root = training.Root;
        // Only creators belong to forward; following Grad here would introduce backward cycles.
        var networkValues = training.OutputIds.SelectMany(id => GraphTraversal.Traverse(
            training.NodeValues[id], tensor => tensor.Creator?.Inputs ?? [])).ToHashSet();
        var snapshots = GraphTraversal.Traverse(root, tensor => tensor.Creator?.Inputs ?? [])
            .OrderBy(tensor => networkValues.Contains(tensor) ? 0 : 1).ToArray();
        var definitions = training.Nodes.ToDictionary(node => node.Id);

        foreach (var snapshot in snapshots)
        {
            var name = snapshot.SourceNodeId is { } id
                ? definitions[id].Name
                : null;

            if (snapshot == root)
                name = "Erro";

            if (snapshot.TargetNodeId is { } targetId)
                name = training.OutputIds.Count == 1 ? "Valor esperado" : $"Valor esperado · {definitions[targetId].Name}";

            if (name is null && snapshot.Creator is null)
                name = training.OutputIds.Count == 1 && snapshot == root.Creator?.Inputs.LastOrDefault()
                    ? "Quantidade de elementos"
                    : training.OutputIds.Count == 1 ? "Valor esperado" : "Constante";

            if (name is null && !networkValues.Contains(snapshot))
                name = snapshot.Creator?.Name switch
                {
                    "Subtract" => "Diferença da previsão",
                    "MultiplyElements" => "Erro ao quadrado",
                    "Sum" => "Soma dos erros",
                    _ => null
                };

            if (training.OutputIds.Count > 1 &&
                snapshot != root &&
                !networkValues.Contains(snapshot) &&
                snapshot.Creator is not null)
            {
                var targetIds = GraphTraversal.Traverse(snapshot, tensor => tensor.Creator?.Inputs ?? [])
                    .Where(tensor => tensor.TargetNodeId.HasValue).Select(tensor => tensor.TargetNodeId!.Value).Distinct().ToArray();

                if (targetIds.Length == 1 && name is not null)
                    name += $" · {definitions[targetIds[0]].Name}";
            }

            var value = AddValue(snapshot, name);

            value.Context = snapshot.SourceNodeId is { } sourceId
                ? definitions[sourceId].Kind == NetworkNodeKind.Parameter ? "parâmetro · antes da atualização" : "rede"
                : "função de erro";

            value.IsParameter = snapshot.SourceNodeId is { } parameterId &&
                                definitions[parameterId].Kind == NetworkNodeKind.Parameter;

            _values.Add(snapshot, value);
            _forwardValues.Add(value);

            if (snapshot.SourceNodeId is { } inputId && training.InputIds.Contains(inputId))
                _inputs.Add(value);

            if (snapshot.Creator is not { } operation)
                continue;

            var phase = networkValues.Contains(snapshot)
                ? PlaybackPhase.Forward
                : PlaybackPhase.Loss;

            var inputs = operation.Inputs.Select(Value).ToArray();

            var view = new OperationViewModel(value, inputs, operations[operation.Name], phase);

            _steps.Add(new PlaybackStep(phase, [view], $"{view.DisplayName} · {value.Name}"));
        }

        foreach (var value in _forwardValues)
            value.MathSymbol = value.Snapshot == root
                ? "L"
                : value.Name switch
                {
                    "Entrada" => "x",
                    "Escala da entrada" => "c",
                    "Pesos ocultos" => "W_1",
                    "Pesos de saída" => "W_2",
                    "Peso" => "w",
                    "Viés" => "b",
                    "Características" => "u",
                    "Projeção" => "z",
                    "Soma com viés" => "a",
                    "Ativação quadrática" => "h",
                    "Saída matricial" => "o",
                    "Previsão" => @"\hat{y}",
                    "Valor esperado" => "y",
                    "Diferença da previsão" => "d",
                    "Erro ao quadrado" => "e",
                    "Soma dos erros" => "E",
                    "Quantidade de elementos" => "N",
                    _ => value.MathSymbol
                };

        foreach (var value in _tensors.Where(value => value.Source is not null))
            value.MathSymbol = value.Source!.MathSymbol;
    }

    private void AddBackward(TensorSnapshot root)
    {
        if (root.Grad is not { } seed)
            return;

        var seedValue = Value(seed);

        seedValue.Context = "gradiente do erro em relação a ele mesmo";
        seedValue.MathSymbol = @"\frac{\partial L}{\partial L}";

        _gradients[root] = seedValue;

        var seedGroup = new BackwardGroupBuilder(AddValue);
        seedGroup.Add(seedValue, [.. seed.Creator!.Inputs.Select(Value)], operations["Seed"],
            "A derivada de L em relação a ela mesma é 1.");
        _steps.Add(new PlaybackStep(
            PlaybackPhase.Backward,
            seedGroup.Calculations,
            "Objetivos da retropropagação",
            RuleLatex: @"\frac{\partial L}{\partial L}=1"));

        foreach (var step in root.BackwardSteps)
            AddBackwardStep(step);
    }

    private void AddBackwardStep(BackwardStepSnapshot step)
    {
        var group = new BackwardGroupBuilder(AddValue);
        var calculatedContributions = new Dictionary<GradientContributionSnapshot, TensorViewModel>();
        var forwardOutput = Value(step.Output);

        var incoming = _gradients[step.Output];

        string Symbol(TensorSnapshot tensor)
            => tensor == step.IncomingGradient
                ? MathNotation.Gradient(forwardOutput.MathSymbol)
                : tensor.Creator is null && tensor.Data.Count == 1 && !_forwardValues.Contains(Value(tensor))
                    ? MathNotation.Number(tensor.Data[0])
                    : Value(tensor).MathSymbol;

        var accumulations = step.Contributions
            .Where(contribution => contribution.PreviousGradient is not null)
            .Select(contribution => contribution.AccumulatedGradient)
            .ToHashSet();

        foreach (var calculation in step.Calculations)
        {
            if (accumulations.Contains(calculation))
                continue;

            var inputs = calculation.Creator!.Inputs.Select(input =>
                input == step.IncomingGradient
                    ? incoming
                    : Value(input)).ToArray();

            var output = Value(calculation);

            var contributions = step.Contributions.Where(item => item.Gradient == calculation).ToArray();
            var contribution = contributions.Length == 1 ? contributions[0] : null;
            output.Context = "cálculo do gradiente";
            var calculationPresentation = operations[calculation.Creator.Name];

            if (calculationPresentation.UsesExpressionAsSymbol)
                output.MathSymbol = TensorEquations.Expression(calculation, Symbol, operations);

            if (contribution is not null)
            {
                DescribeContribution(output, contribution, forwardOutput);
                calculatedContributions.Add(contribution, output);
            }

            var view = group.Add(output, inputs, calculationPresentation);
            view.ContributionIndex = contribution?.InputIndex;
        }

        foreach (var contribution in step.Contributions)
        {
            var target = Value(contribution.Input);
            var source = contribution.Gradient == step.IncomingGradient ? incoming : Value(contribution.Gradient);

            if (!calculatedContributions.TryGetValue(contribution, out var gradient))
            {
                gradient = AddValue(contribution.Gradient);
                gradient.Source = source;
                DescribeContribution(gradient, contribution, forwardOutput);

                var view = group.Add(gradient, [source], operations["ChainRule"]);
                view.ContributionIndex = contribution.InputIndex;
            }

            if (contribution.PreviousGradient is not null)
            {
                var previous = _gradients[contribution.Input];
                var total = Value(contribution.AccumulatedGradient);

                total.Name = $"Gradiente de {target.Name}";
                total.Context = "soma das contribuições recebidas";
                total.MathSymbol = MathNotation.Gradient(target.MathSymbol);

                group.Add(total, [previous, gradient], operations["Add"]);

                _gradients[contribution.Input] = total;
            }
            else
                _gradients[contribution.Input] = gradient;
        }

        group.NameIncomingGradient(incoming, MathNotation.Gradient(forwardOutput.MathSymbol));
        DerivativeCorrespondence.Describe(step, group.Calculations, Symbol, tensor => Value(tensor).Name, operations);

        var creator = step.Output.Creator!;
        var presentation = operations[creator.Name];
        var context = new DerivativeContext(step, tensor => Value(tensor).MathSymbol);
        _steps.Add(
            new PlaybackStep(
                PlaybackPhase.Backward,
                group.Calculations,
                $"Derivando {forwardOutput.Name} · {presentation.DisplayName(context.Repeated)}",
                forwardOutput,
                presentation.GradientRule(context),
                TensorEquations.Describe(forwardOutput, creator.Inputs.Select(Value).ToArray(), operations),
                presentation.LocalDerivative(context),
                presentation.LocalDerivativeDescription(context),
                string.Join(" · ", step.Contributions.Select(contribution =>
                    $"Entrada {contribution.InputIndex + 1}: contribuição para {Value(contribution.Input).Name}"))
            )
        );
    }

    private void DescribeContribution(
        TensorViewModel gradient,
        GradientContributionSnapshot contribution,
        TensorViewModel forwardOutput)
    {
        var target = Value(contribution.Input);
        gradient.Name = $"Contribuição da entrada {contribution.InputIndex + 1} para {target.Name}";
        gradient.Context = "";
        gradient.IsGradient = true;
        gradient.MathSymbol = $"c_{{{forwardOutput.MathSymbol},{contribution.InputIndex + 1}}}";
    }

    private void AddUpdates(TrainingSnapshot training)
    {
        var optimizer = operations.Optimizer(training.OptimizerName);

        foreach (var update in training.Updates)
        {
            var before = Value(update.Before);
            var gradient = _gradients[update.Before];

            gradient.Name = $"Gradiente de {before.Name}";
            gradient.MathSymbol = MathNotation.Gradient(before.MathSymbol);
            gradient.KeepAfterBackward = true;
            gradient.Context = "usado na atualização";

            var after = AddValue(update.After, before.Name + "′");

            after.Context = "parâmetro · depois da atualização";
            after.MathSymbol = before.MathSymbol + "^{\\mathrm{novo}}";

            after.IsParameter = true;
            var operation = new OperationViewModel(
                after,
                [before, gradient],
                optimizer.Update,
                PlaybackPhase.Update,
                $"{optimizer.DisplayName} · taxa de aprendizagem {training.LearningRate:G4}.")
            {
                LearningRate = training.LearningRate,
                OptimizerDetails = update.OptimizerDetails
            };
            _steps.Add(new PlaybackStep(PlaybackPhase.Update, [operation], operation.DisplayName));
        }
    }
}
