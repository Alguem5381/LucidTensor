using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

public sealed partial class Tensor
{
    internal int Version { get; private set; }

    public bool RequiresGrad { get; private set; }
    public bool IsLeaf => Creator is null;

    public OperationRecord? Creator { get; private set; }

    /// <summary>Accumulated gradient for leaves. Intermediate gradients are local to Backward.</summary>
    public Tensor? Grad { get; private set; }

    public Tensor RequireGradient()
    {
        if (!IsLeaf)
            throw new InvalidOperationException("Only leaves can be registered as parameters.");

        RequiresGrad = true;
        return this;
    }

    public Tensor Detach() => new(_shape, _data);

    public void ZeroGrad() => Grad = null;

    /// <summary>Explicit update of a leaf, permitted only inside NoGrad.</summary>
    public void AddInPlace(Tensor other, float alpha = 1f)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (Autograd.IsRecording || !IsLeaf)
            throw new InvalidOperationException("In-place updates require a leaf tensor " +
                                                "and an Autograd.NoGrad scope.");

        if (!Shape.SequenceEqual(other.Shape))
            throw new ArgumentException("Update shapes must match.", nameof(other));

        if (!float.IsFinite(alpha))
            throw new ArgumentOutOfRangeException(nameof(alpha));

        for (var i = 0; i < Length; i++)
            _data[i] += alpha * other._data[i];

        Version++;
    }

    private static Tensor Record(
        Tensor result,
        string name,
        Tensor[] inputs,
        Func<Tensor, Tensor[]> propagateGradient)
    {
        if (Autograd.IsRecording && inputs.Any(input => input.RequiresGrad))
        {
            result.RequiresGrad = true;
            result.Creator = new OperationRecord(name, inputs, propagateGradient);
        }

        // A observação fica fora da condição de autograd para enxergar também
        // as operações do backward, executadas com NoGrad ativo.
        SnapshotBuilder.Record(result, name, inputs);

        return result;
    }

    /// <summary>Copies this tensor's available graph, values, and stored leaf gradients into an independent snapshot.</summary>
    /// <remarks>
    /// Does not run backward or recover connections already released by it.
    /// Use <see cref="BackwardWithSnapshot"/> to capture intermediate gradients and their calculations.
    /// </remarks>
    public TensorSnapshot Snapshot() => SnapshotBuilder.Copy(this);

    /// <summary>Computes gradients from this output and accumulates them in gradient-tracking leaves.</summary>
    /// <param name="gradient">The gradient seed, with the same shape as this output. May be omitted only for a rank-zero output, where it defaults to one.</param>
    /// <param name="retainGraph">Whether to keep the recorded operations for another backward pass. Defaults to false.</param>
    /// <remarks>Leaf gradients accumulate across calls until cleared with <see cref="ZeroGrad"/>.</remarks>
    /// <exception cref="InvalidOperationException">Gradient tracking is disabled for this tensor, a required seed is missing, or a recorded operation was released or its inputs modified.</exception>
    /// <exception cref="ArgumentException">The seed shape differs from the output shape.</exception>
    public void Backward(Tensor? gradient = null, bool retainGraph = false)
        => BackwardCore(gradient, retainGraph, takeSnapshot: false);

    /// <summary>Computes gradients and captures the forward graph and gradient calculations before releasing operations.</summary>
    /// <param name="gradient">The gradient seed, with the same shape as this output. May be omitted only for a rank-zero output, where it defaults to one.</param>
    /// <param name="retainGraph">Whether to keep the original operations for another backward pass. The snapshot remains available either way.</param>
    /// <returns>An independent snapshot rooted at this output. Intermediate gradients belong to this call; leaf gradients include previous accumulation.</returns>
    /// <remarks>Uses the same differentiation and accumulation rules as <see cref="Backward"/>.</remarks>
    /// <exception cref="InvalidOperationException">Gradient tracking is disabled for this tensor, a required seed is missing, or a recorded operation was released or its inputs modified.</exception>
    /// <exception cref="ArgumentException">The seed shape differs from the output shape.</exception>
    public TensorSnapshot BackwardWithSnapshot(Tensor? gradient = null, bool retainGraph = false)
        => BackwardCore(gradient, retainGraph, takeSnapshot: true)!;

    private TensorSnapshot? BackwardCore(Tensor? gradient, bool retainGraph, bool takeSnapshot)
    {
        if (!RequiresGrad)
            throw new InvalidOperationException("This tensor does not track gradients.");

        if (gradient is null && Rank != 0)
            throw new InvalidOperationException("A non-scalar output requires an explicit gradient seed.");

        // A derivada de uma perda escalar por ela mesma é 1.
        // Para saída não escalar, o chamador fornece uma semente com o mesmo shape.
        gradient ??= Scalar(1f);

        if (!Shape.SequenceEqual(gradient.Shape))
            throw new ArgumentException("Gradient seed shape must match output.", nameof(gradient));

        // O percurso entrega cada entrada antes dos resultados que dependem dela.
        // Validamos todo o histórico antes de começar a calcular os gradientes.
        var order = new List<Tensor>();

        // As últimas entradas são visitadas primeiro para fixar a ordem de acumulação.
        var traversal = GraphTraversal.Traverse(
            this,
            static tensor => tensor.Creator?.Inputs
                .Reverse()
                .Where(input => input.RequiresGrad) ?? []);

        foreach (var value in traversal)
        {
            value.Creator?.Validate();
            order.Add(value);
        }

        // Os dois métodos públicos usam o mesmo cálculo. Apenas a versão com foto
        // abre um escopo de observação, encerrado pelo using
        using var snapshots = takeSnapshot ? new SnapshotBuilder() : null;

        // As contas do backward não devem criar outro grafo de diferenciação
        using var noGrad = Autograd.NoGrad();

        // gradients[t] representa a derivada da saída escolhida em relação a t.
        // Os gradientes intermediários existem apenas durante esta chamada.
        var gradients = new Dictionary<Tensor, Tensor> { [this] = gradient.Detach() };

        // Detach copia a semente sem conservar seu histórico de diferenciação.
        // Seed registra a origem dessa cópia para que a foto mantenha a conexão.
        SnapshotBuilder.Record(gradients[this], "Seed", [gradient]);

        // Invertemos a lista para percorrer dos resultados até as entradas. Assim,
        // todas as contribuições chegam a um tensor antes de ele propagar seu gradiente.
        order.Reverse();

        foreach (var value in order)
        {
            var g = gradients[value];

            if (value.Creator is not { } creator)
                continue;

            // Todas as operações da regra de derivação e de sua acumulação serão
            // associadas à saída do forward que estamos processando neste passo.
            snapshots?.ForwardOutput = value;

            // Cada operação aplica sua regra da cadeia e devolve uma contribuição
            var contributions = creator.PropagateGradient(g);

            // Em u + u, as duas entradas são o mesmo objeto, logo somamos as duas
            // contribuições. Visitar u uma só vez não elimina suas ocorrências em uma soma.
            for (var index = 0; index < creator.Inputs.Count; index++)
            {
                var input = creator.Inputs[index];

                if (!input.RequiresGrad)
                    continue;

                gradients[input] = gradients.TryGetValue(input, out var previous)
                    ? previous + contributions[index]
                    : contributions[index];
            }
        }

        // A acumulação entre chamadas de backward não pertence à última operação
        // visitada; por isso, removemos essa associação antes de atualizar as folhas.
        snapshots?.ForwardOutput = null;

        // Só as folhas conservam Grad. Chamadas diferentes também acumulam nele
        foreach (var value in order.Where(value => value.IsLeaf))
            value.Grad = value.Grad is null
                ? gradients[value]
                : value.Grad + gradients[value];

        // Aqui ainda temos as conexões do forward e os gradientes intermediários.
        // Depois de Release, as entradas das operações originais serão descartadas.
        var snapshot = takeSnapshot ? SnapshotBuilder.Copy(this, gradients) : null;

        // Liberamos o que foi salvo para derivação
        if (retainGraph)
            return snapshot;

        foreach (var value in order)
            value.Creator?.Release();

        return snapshot;
    }
}
