using System.Collections.ObjectModel;
using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

/// <summary>A read-only capture of one training step's calculations and parameter updates.</summary>
/// <remarks>Captured values remain unchanged when the network is trained again.</remarks>
public sealed class TrainingSnapshot
{
    private static readonly IEqualityComparer<TensorSnapshot> TensorIdentity =
        EqualityComparer<TensorSnapshot>.Create(
            (left, right) => left?.Id == right?.Id,
            tensor => tensor.Id);

    /// <summary>The identifier of the graph used to build the captured network.</summary>
    public Guid GraphId { get; }
    /// <summary>The graph revision used to build the captured network.</summary>
    public int GraphVersion { get; }
    /// <summary>The network node definitions at capture time. Parameter data contains initial values; see <see cref="NodeValues"/> for captured values.</summary>
    public IReadOnlyList<NetworkNode> Nodes { get; }
    /// <summary>The input node identifiers of the captured network.</summary>
    public IReadOnlyList<Guid> InputIds { get; }
    /// <summary>The output node identifiers of the captured network.</summary>
    public IReadOnlyList<Guid> OutputIds { get; }
    /// <summary>The captured loss tensor, from which the forward calculations and gradients can be traversed.</summary>
    public TensorSnapshot Root { get; }
    /// <summary>The tensors reachable from <see cref="Root"/> that are associated with network nodes, keyed by node identifier.</summary>
    public IReadOnlyDictionary<Guid, TensorSnapshot> NodeValues { get; }
    /// <summary>The parameter values before and after the update, together with the gradients used.</summary>
    public IReadOnlyList<ParameterUpdate> Updates { get; }

    /// <summary>The optimizer type used for this update.</summary>
    public string OptimizerName { get; }
    /// <summary>The learning rate configured before the captured optimizer step.</summary>
    public float LearningRate { get; }

    internal TrainingSnapshot(
        Network network,
        TensorSnapshot root,
        ParameterUpdate[] updates,
        string optimizerName,
        float learningRate)
    {
        GraphId = network.GraphId;
        GraphVersion = network.Version;
        Nodes = network.Nodes;
        InputIds = Array.AsReadOnly(network.Inputs.Select(node => node.Id).ToArray());
        OutputIds = Array.AsReadOnly(network.Outputs.Select(node => node.Id).ToArray());
        Root = root;
        Updates = Array.AsReadOnly(updates);
        OptimizerName = optimizerName;
        LearningRate = learningRate;

        var values = new Dictionary<Guid, TensorSnapshot>();

        foreach (var tensor in Traverse(root))
            if (tensor.SourceNodeId is { } id)
                values[id] = tensor;

        NodeValues = new ReadOnlyDictionary<Guid, TensorSnapshot>(values);
    }

    /// <summary>Enumerates a captured tensor and its reachable operation inputs and gradients, visiting each snapshot ID once.</summary>
    /// <param name="root">The starting tensor within a single snapshot graph.</param>
    /// <returns>A depth-first sequence visiting each tensor before its descendants, with operation inputs in reverse order followed by the gradient.</returns>
    public static IEnumerable<TensorSnapshot> Traverse(TensorSnapshot root)
        => GraphTraversal.Traverse(root, GetChildren, TraversalOrder.PreOrder, TensorIdentity);

    private static IEnumerable<TensorSnapshot> GetChildren(TensorSnapshot tensor)
    {
        // Preserva o percurso anterior: últimas entradas primeiro, gradiente por último.
        if (tensor.Creator is { } operation)
            foreach (var input in operation.Inputs.Reverse())
                yield return input;

        if (tensor.Grad is { } gradient)
            yield return gradient;
    }
}
