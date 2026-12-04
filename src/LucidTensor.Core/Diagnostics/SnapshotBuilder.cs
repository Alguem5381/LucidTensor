namespace LucidTensor.Core.Diagnostics;

/// <summary>Observes backward calculations for capture.</summary>
internal sealed class SnapshotBuilder : IDisposable
{
    // Permite que Record encontre a captura ativa no mesmo contexto de execução.
    // O escopo existe somente durante BackwardWithSnapshot.
    private static readonly AsyncLocal<SnapshotBuilder?> Current = new();
    private readonly SnapshotBuilder? _previous;
    private readonly Dictionary<Tensor, RecordedOperation> _operations = [];

    // Identifica a saída do forward cuja regra de derivação está sendo executada.
    internal Tensor? ForwardOutput { get; set; }

    internal SnapshotBuilder()
    {
        _previous = Current.Value;
        Current.Value = this;
    }

    internal static void Record(Tensor output, string name, Tensor[] inputs)
    {
        if (Current.Value is not { } builder)
            return;

        // Os tensores reais são mantidos temporariamente para reconstruir as conexões.
        // Nenhuma função de derivação é guardada; os valores serão copiados em Copy.
        builder._operations[output] = new RecordedOperation(name, inputs, builder.ForwardOutput);
    }

    internal static TensorSnapshot Copy(Tensor root, IReadOnlyDictionary<Tensor, Tensor>? gradients = null)
    {
        // Cada tensor original recebe uma única cópia nesta foto. Isso preserva,
        // por exemplo, as duas entradas de x.Square() apontando para o mesmo x.
        var copies = new Dictionary<Tensor, TensorSnapshot>();
        var operations = Current.Value?._operations;

        return CopyTensor(root);

        TensorSnapshot CopyTensor(Tensor tensor)
        {
            if (copies.TryGetValue(tensor, out var existing))
                return existing;

            var copy = new TensorSnapshot(copies.Count + 1, tensor);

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
                    calculation?.Name ?? tensor.Creator!.Name, copiedInputs, forwardId);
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
    }

    private sealed record RecordedOperation(string Name, IReadOnlyList<Tensor> Inputs, Tensor? ForwardOutput);
}
