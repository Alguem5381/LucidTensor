using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

/// <summary>An executable network with fixed connections and shapes and its own trainable parameters.</summary>
public sealed class Network : Module
{
    private readonly Dictionary<Guid, Tensor> _values = [];
    private readonly Dictionary<Guid, IReadOnlyList<int>> _shapes = [];

    /// <summary>The identifier of the graph from which this network was built.</summary>
    public Guid GraphId { get; }
    /// <summary>The graph revision used to build this network.</summary>
    public int Version { get; }

    /// <summary>The node definitions in evaluation order, with each operand before the operations that use it.</summary>
    public IReadOnlyList<NetworkNode> Nodes { get; }

    /// <summary>The input node's identifier.</summary>
    public Guid InputId { get; }
    /// <summary>The output node's identifier.</summary>
    public Guid OutputId { get; }

    /// <summary>The required input dimensions, or an empty list for a scalar.</summary>
    public IReadOnlyList<int> InputShape => _shapes[InputId];
    /// <summary>The output dimensions, or an empty list for a scalar.</summary>
    public IReadOnlyList<int> OutputShape => _shapes[OutputId];

    internal Network(NetworkGraph graph)
    {
        GraphId = graph.Id;
        Version = graph.Version;
        OutputId = graph.OutputId ?? throw new InvalidOperationException("Choose the network output.");

        var definitions = graph.Nodes.ToDictionary(node => node.Id);
        var ordered = new List<NetworkNode>();
        var orderedIds = new HashSet<Guid>();
        var traversal = GraphTraversal.Traverse(OutputId, id => definitions[id].Inputs);

        foreach (var id in traversal)
        {
            var node = definitions[id];

            // Em uma rede sem ciclos, a pós-ordem entrega todas as entradas antes
            // de quem depende delas. Uma entrada ainda não ordenada indica um ciclo.
            if (node.Inputs.Any(input => !orderedIds.Contains(input)))
                throw new InvalidOperationException("Network connections contain a cycle.");

            orderedIds.Add(id);
            ordered.Add(node);
        }

        if (ordered.Count != definitions.Count)
            throw new InvalidOperationException("Every node must be connected to the output.");

        var inputs = ordered.Where(node => node.Kind == NetworkNodeKind.Input).ToArray();

        if (inputs.Length != 1)
            throw new InvalidOperationException("This version requires exactly one input node.");

        InputId = inputs[0].Id;
        Nodes = ordered.AsReadOnly();

        foreach (var node in Nodes)
        {
            _shapes[node.Id] = node.Kind == NetworkNodeKind.Operation
                ? Array.AsReadOnly(NetworkOperations.InferShape(
                    node.Operation!.Value,
                    [.. node.Inputs.Select(id => _shapes[id].ToArray())]
                ))
                : node.Shape;

            if (node.Kind is not (NetworkNodeKind.Parameter or NetworkNodeKind.Constant))
                continue;

            var tensor = new Tensor([.. node.Shape], [.. node.Data]);

            _values[node.Id] = node.Kind == NetworkNodeKind.Parameter
                ? RegisterParameter(node.Id.ToString(), tensor)
                : tensor;
        }
    }

    /// <summary>Returns a node's dimensions, including inferred dimensions for operation nodes.</summary>
    /// <exception cref="KeyNotFoundException">The identifier does not belong to this network.</exception>
    public IReadOnlyList<int> GetShape(Guid nodeId) => _shapes[nodeId];

    /// <summary>Returns the trainable tensor used by this network, with its current values and stored gradient.</summary>
    /// <exception cref="ArgumentException">The identifier does not refer to a parameter in this network.</exception>
    public Tensor GetParameter(Guid nodeId)
    {
        return Nodes.Any(node => node.Id == nodeId && node.Kind == NetworkNodeKind.Parameter)
            ? _values[nodeId]
            : throw new ArgumentException("Node is not a parameter.", nameof(nodeId));
    }

    /// <summary>Evaluates the network using its current parameter values.</summary>
    /// <param name="input">A tensor whose shape exactly matches <see cref="InputShape"/>.</param>
    /// <remarks>Use an <see cref="Autograd.NoGrad"/> scope to evaluate without recording a differentiation graph.</remarks>
    public Tensor Forward(Tensor input) => Execute(input, null);

    internal Tensor Execute(Tensor input, Dictionary<Tensor, Guid>? sources)
    {
        ArgumentNullException.ThrowIfNull(input);

        if (!input.HasShape(InputShape))
            throw new ArgumentException("Input shape does not match the network.", nameof(input));

        var values = new Dictionary<Guid, Tensor>(_values) { [InputId] = input };

        foreach (var node in Nodes)
        {
            if (node.Kind == NetworkNodeKind.Operation)
            {
                var operands = node.Inputs.Select(id => values[id]).ToArray();
                values[node.Id] = NetworkOperations.Evaluate(node.Operation!.Value, operands);

                if (sources is not null)
                    AssociateCalculationsWithNode(values[node.Id], node.Id, sources);
            }

            sources?[values[node.Id]] = node.Id;
        }

        return values[OutputId];
    }

    private static void AssociateCalculationsWithNode(
        Tensor output, Guid nodeId, IReadOnlyDictionary<Tensor, Guid> knownOutputs)
    {
        if (knownOutputs.ContainsKey(output))
            return;

        // Um nó como Mean gera Sum e Divide. Ambos pertencem ao mesmo nó da rede,
        // mas as saídas de nós anteriores delimitam o percurso e conservam sua origem.
        var calculations = GraphTraversal.Traverse(
            output,
            tensor => SnapshotBuilder.GetOperationInputs(tensor)
                .Where(input => !knownOutputs.ContainsKey(input))
                .Reverse(),
            TraversalOrder.PreOrder
        );

        foreach (var tensor in calculations)
        {
            if (tensor.Creator is { } creator)
                creator.SourceNodeId = nodeId;

            SnapshotBuilder.SetSourceNodeId(tensor, nodeId);
        }
    }
}
