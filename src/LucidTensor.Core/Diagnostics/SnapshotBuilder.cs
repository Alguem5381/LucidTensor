namespace LucidTensor.Core.Diagnostics;

/// <summary>Records forward and backward operations for snapshot capture.</summary>
internal sealed class SnapshotBuilder : IDisposable
{
    // Permite que Record encontre a captura ativa no mesmo contexto de execução.
    // Uma sessão pode observar também o forward, incluindo ramos sem gradientes.
    private static readonly AsyncLocal<SnapshotBuilder?> Current = new();
    private readonly SnapshotBuilder? _previous;
    private readonly Dictionary<Tensor, RecordedOperation> _operations;
    private readonly Dictionary<Tensor, Guid> _targets;

    private readonly List<CapturedBackwardStep> _backwardSteps = [];
    private readonly List<Tensor> _backwardCalculations = [];

    // Identifica a saída do forward cuja regra de derivação está sendo executada.
    internal Tensor? ForwardOutput { get; set; }

    internal SnapshotBuilder()
    {
        _previous = Current.Value;
        _operations = _previous is null ? [] : new(_previous._operations);
        _targets = _previous is null ? [] : new(_previous._targets);
        Current.Value = this;
    }

    internal static void SetTarget(Tensor tensor, Guid outputId)
    {
        if (Current.Value is { } builder)
            builder._targets[tensor] = outputId;
    }

    internal static void Record(Tensor output, string name, Tensor[] inputs, OperationOptions? options = null)
    {
        if (Current.Value is not { } builder)
            return;

        // Os tensores reais são mantidos temporariamente para reconstruir as conexões.
        // Nenhuma função de derivação é guardada; os valores serão copiados em Copy.
        builder._operations[output] = new RecordedOperation(name, inputs, builder.ForwardOutput, options ?? OperationOptions.Default);

        if (builder.ForwardOutput is not null)
            builder._backwardCalculations.Add(output);
    }

    internal void BeginBackwardStep(Tensor output)
    {
        ForwardOutput = output;
        _backwardCalculations.Clear();
    }

    internal void EndBackwardStep(
        Tensor output,
        Tensor incomingGradient,
        IReadOnlyList<CapturedGradientContribution> contributions)
    {
        _backwardSteps.Add(new CapturedBackwardStep(output, incomingGradient,
            _backwardCalculations.ToArray(), contributions));
        _backwardCalculations.Clear();
        ForwardOutput = null;
    }

    internal static IReadOnlyList<Tensor> GetOperationInputs(Tensor output)
    {
        RecordedOperation? operation = null;
        Current.Value?._operations.TryGetValue(output, out operation);

        // A captura conserva também operações que não criaram histórico no autograd.
        return operation?.Inputs ?? output.Creator?.Inputs ?? [];
    }

    internal static void SetSourceNodeId(Tensor output, Guid nodeId)
    {
        if (Current.Value is { } builder && builder._operations.TryGetValue(output, out var operation))
            operation.SourceNodeId = nodeId;
    }

    internal static TensorSnapshot Copy(
        Tensor root,
        IReadOnlyDictionary<Tensor, Tensor>? gradients = null,
        IReadOnlyDictionary<Tensor, Guid>? sourceNodes = null)
    {
        // Cada tensor original recebe uma única cópia nesta foto. Isso preserva,
        // por exemplo, as duas entradas de x.Square() apontando para o mesmo x.
        var copies = new Dictionary<Tensor, TensorSnapshot>();
        var operations = Current.Value?._operations;

        var result = CopyTensor(root);

        if (Current.Value is { } builder)
        {
            var steps = builder._backwardSteps.Select(CopyBackwardStep).ToArray();
            result.BackwardSteps = Array.AsReadOnly(steps);
        }

        return result;

        BackwardStepSnapshot CopyBackwardStep(CapturedBackwardStep step)
        {
            var calculations = Array.AsReadOnly(step.Calculations.Select(CopyTensor).ToArray());
            var contributions = Array.AsReadOnly(step.Contributions.Select(CopyContribution).ToArray());

            return new BackwardStepSnapshot(CopyTensor(step.Output), CopyTensor(step.IncomingGradient),
                calculations, contributions);
        }

        GradientContributionSnapshot CopyContribution(CapturedGradientContribution contribution)
        {
            var previous = contribution.PreviousGradient is { } gradient ? CopyTensor(gradient) : null;

            return new GradientContributionSnapshot(
                contribution.InputIndex,
                CopyTensor(contribution.Input),
                CopyTensor(contribution.Gradient),
                previous,
                CopyTensor(contribution.AccumulatedGradient));
        }

        TensorSnapshot CopyTensor(Tensor tensor)
        {
            if (copies.TryGetValue(tensor, out var existing))
                return existing;

            var sourceNodeId = sourceNodes is not null && sourceNodes.TryGetValue(tensor, out var id)
                ? id
                : (Guid?)null;

            Guid? targetId = Current.Value?._targets.TryGetValue(tensor, out var target) == true ? target : null;
            var copy = new TensorSnapshot(copies.Count + 1, tensor, sourceNodeId, targetId);

            // Registrar antes da recursão também resolve ciclos: x aponta para seu
            // gradiente, e o cálculo desse gradiente pode voltar a usar o próprio x.
            copies.Add(tensor, copy);

            RecordedOperation? calculation = null;
            operations?.TryGetValue(tensor, out calculation);

            // No backward, NoGrad deixa o Creator real vazio. Nesse caso, as conexões
            // vêm das operações observadas. Para o forward, usamos o Creator existente.
            var inputs = calculation?.Inputs ?? tensor.Creator?.Inputs;

            if (inputs is not null)
            {
                var copiedInputs = new TensorSnapshot[inputs.Count];

                for (var index = 0; index < inputs.Count; index++)
                    copiedInputs[index] = CopyTensor(inputs[index]);

                // O ID pertence à mesma foto, permitindo relacionar o cálculo da
                // derivada ao nó do forward sem conservar uma referência ao original.
                var forwardId = calculation?.ForwardOutput is { } forwardOutput
                    ? CopyTensor(forwardOutput).Id
                    : (int?)null;

                copy.Creator = new OperationSnapshot(
                    calculation?.Name ?? tensor.Creator!.Name,
                    copiedInputs,
                    forwardId,
                    calculation?.SourceNodeId ??
                    calculation?.ForwardOutput?.Creator?.SourceNodeId ?? tensor.Creator?.SourceNodeId ?? sourceNodeId,
                    calculation?.Options ?? tensor.Creator?.Options
                );
            }

            // Folhas já conservam o gradiente acumulado em Grad. Intermediários
            // só têm o gradiente da chamada atual no dicionário local do backward.
            var gradient = tensor.Grad;

            if (gradient is null && gradients is not null)
                gradients.TryGetValue(tensor, out gradient);

            // O mesmo mapa copia também o grafo do gradiente e suas referências
            // aos tensores do forward; não copiamos apenas seu valor final.
            if (gradient is not null)
                copy.Grad = CopyTensor(gradient);

            return copy;
        }
    }

    public void Dispose()
    {
        Current.Value = _previous;
        ForwardOutput = null;

        // A foto devolvida contém apenas cópias. As referências aos tensores reais
        // usadas durante a observação deixam de ser necessárias ao encerrar o escopo.
        _operations.Clear();
        _targets.Clear();
        _backwardSteps.Clear();
        _backwardCalculations.Clear();
    }

    private sealed record RecordedOperation(string Name, IReadOnlyList<Tensor> Inputs, Tensor? ForwardOutput, OperationOptions Options)
    {
        internal Guid? SourceNodeId { get; set; }
    }
}
