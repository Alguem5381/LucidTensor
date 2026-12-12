using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

public sealed partial class Tensor
{
    internal int Version { get; private set; }

    /// <summary>Whether this tensor participates in gradient computation when recording is enabled.</summary>
    public bool RequiresGrad { get; private set; }

    /// <summary>Whether this tensor has no recorded creating operation.</summary>
    public bool IsLeaf => Creator is null;

    /// <summary>The operation that created this tensor, or null when no operation was recorded.</summary>
    public OperationRecord? Creator { get; private set; }

    /// <summary>The accumulated gradient for a leaf tensor, or null before accumulation or after <see cref="ZeroGrad"/>.</summary>
    /// <remarks>Intermediate tensor gradients are available only in snapshots captured during backward.</remarks>
    public Tensor? Grad { get; private set; }

    /// <summary>Enables gradient tracking on this leaf tensor and returns the same instance.</summary>
    /// <exception cref="InvalidOperationException">The tensor has a recorded creating operation.</exception>
    public Tensor RequireGradient()
    {
        if (!IsLeaf)
            throw new InvalidOperationException("Only leaves can be registered as parameters.");

        RequiresGrad = true;
        return this;
    }

    /// <summary>Returns an independent copy of the values with no gradient tracking, gradient, or creating operation.</summary>
    public Tensor Detach() => new(_shape, _data);

    /// <summary>Clears this tensor's stored gradient so the next backward pass starts fresh.</summary>
    public void ZeroGrad() => Grad = null;

    /// <summary>Updates this leaf tensor in place by adding <paramref name="alpha"/> times <paramref name="other"/>.</summary>
    /// <param name="other">The update tensor, with exactly the same shape.</param>
    /// <param name="alpha">A finite scale factor for the update.</param>
    /// <remarks>
    /// Requires an active <see cref="Autograd.NoGrad"/> scope. Finish backward before updating a tensor
    /// saved by an operation; otherwise that operation's next backward pass will fail validation.
    /// </remarks>
    public void AddInPlace(Tensor other, float alpha = 1f)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (Autograd.IsRecording || !IsLeaf)
            throw new InvalidOperationException("In-place updates require a leaf tensor " +
                                                "and an Autograd.NoGrad scope.");

        if (!HasSameShape(other))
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
        Func<Tensor, Tensor[]> propagateGradient,
        OperationOptions? options = null)
    {
        if (Autograd.IsRecording && inputs.Any(input => input.RequiresGrad))
        {
            result.RequiresGrad = true;
            result.Creator = new OperationRecord(name, inputs, propagateGradient, options);
        }

        // A observação fica fora da condição de autograd para enxergar também
        // as operações do backward, executadas com NoGrad ativo.
        SnapshotBuilder.Record(result, name, inputs, options);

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
    /// <param name="sourceNodes">Optional tensor-to-node associations, copied to <see cref="TensorSnapshot.SourceNodeId"/> for tensors in the captured graph.</param>
    /// <returns>An independent snapshot rooted at this output. Intermediate gradients belong to this call; leaf gradients include previous accumulation.</returns>
    /// <remarks>Uses the same differentiation and accumulation rules as <see cref="Backward"/>.</remarks>
    /// <exception cref="InvalidOperationException">Gradient tracking is disabled for this tensor, a required seed is missing, or a recorded operation was released or its inputs modified.</exception>
    /// <exception cref="ArgumentException">The seed shape differs from the output shape.</exception>
    public TensorSnapshot BackwardWithSnapshot(Tensor? gradient = null, bool retainGraph = false,
        IReadOnlyDictionary<Tensor, Guid>? sourceNodes = null)
        => BackwardCore(gradient, retainGraph, takeSnapshot: true, sourceNodes)!;

    private TensorSnapshot? BackwardCore(Tensor? gradient, bool retainGraph, bool takeSnapshot,
        IReadOnlyDictionary<Tensor, Guid>? sourceNodes = null)
    {
        if (!RequiresGrad)
            throw new InvalidOperationException("This tensor does not track gradients.");

        if (gradient is null && Rank != 0)
            throw new InvalidOperationException("A non-scalar output requires an explicit gradient seed.");

        // A derivada de uma perda escalar por ela mesma é 1.
        // Para saída não escalar, o chamador fornece uma semente com o mesmo shape.
        gradient ??= Scalar(1f);

        if (!HasSameShape(gradient))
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
            snapshots?.BeginBackwardStep(value);

            // Cada operação aplica sua regra da cadeia e devolve uma contribuição
            var contributions = creator.PropagateGradient(g);
            List<CapturedGradientContribution>? capturedContributions = takeSnapshot ? [] : null;

            // Em u + u, as duas entradas são o mesmo objeto, logo somamos as duas
            // contribuições. Visitar u uma só vez não elimina suas ocorrências em uma soma.
            for (var index = 0; index < creator.Inputs.Count; index++)
            {
                var input = creator.Inputs[index];

                if (!input.RequiresGrad)
                    continue;

                gradients.TryGetValue(input, out var previous);
                gradients[input] = previous is null ? contributions[index] : previous + contributions[index];
                capturedContributions?.Add(new CapturedGradientContribution(
                    index, input, contributions[index], previous, gradients[input]));
            }

            if (capturedContributions is not null)
                snapshots!.EndBackwardStep(value, g, capturedContributions.AsReadOnly());
        }

        // A acumulação entre chamadas de backward não pertence à última operação
        // visitada; por isso, removemos essa associação antes de atualizar as folhas.
        snapshots?.ForwardOutput = null;

        // Só as folhas conservam Grad. Chamadas diferentes também acumulam nele
        foreach (var value in order.Where(value => value.IsLeaf))
            value.Grad = value.Grad is { } accumulated
                ? accumulated + gradients[value]
                : gradients[value];

        // Aqui ainda temos as conexões do forward e os gradientes intermediários.
        // Depois de Release, as entradas das operações originais serão descartadas.
        var snapshot = takeSnapshot ? SnapshotBuilder.Copy(this, gradients, sourceNodes) : null;

        // Liberamos o que foi salvo para derivação
        if (retainGraph)
            return snapshot;

        foreach (var value in order)
            value.Creator?.Release();

        return snapshot;
    }
}
