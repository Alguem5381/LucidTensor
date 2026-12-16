using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

/// <summary>An executable network with fixed connections and shapes and its own trainable parameters.</summary>
public sealed class Network : Module
{
    private readonly Dictionary<Guid, Tensor> _values = [];
    private readonly Dictionary<Guid, IReadOnlyList<int>> _shapes = [];

    /// <summary>The identifier of the graph from which this network was built.</summary>
    public Guid GraphId
    {
        get;
    }

    /// <summary>The graph revision used to build this network.</summary>
    public int Version
    {
        get;
    }

    /// <summary>The node definitions in evaluation order, with each operand before the operations that use it.</summary>
    public IReadOnlyList<NetworkNode> Nodes
    {
        get;
    }

    /// <summary>The input nodes in evaluation order.</summary>
    public IReadOnlyList<NetworkNode> Inputs
    {
        get;
    }

    /// <summary>The output nodes in their configured order.</summary>
    public IReadOnlyList<NetworkNode> Outputs
    {
        get;
    }

    /// <summary>The sole input identifier. Throws when the network has multiple inputs.</summary>
    public Guid InputId => Inputs.Count == 1
        ? Inputs[0].Id
        : throw new InvalidOperationException("Use Inputs for a network with multiple input nodes.");

    /// <summary>The sole output identifier. Throws when the network has multiple outputs.</summary>
    public Guid OutputId => Outputs.Count == 1
        ? Outputs[0].Id
        : throw new InvalidOperationException("Use Outputs for a network with multiple output nodes.");

    /// <summary>The sole input's dimensions. Use GetShape for networks with multiple inputs.</summary>
    public IReadOnlyList<int> InputShape => GetShape(InputId);

    /// <summary>The sole output's dimensions. Use GetShape for networks with multiple outputs.</summary>
    public IReadOnlyList<int> OutputShape => GetShape(OutputId);

    internal Network(NetworkGraph graph)
    {
        GraphId = graph.Id;
        Version = graph.Version;

        if (graph.OutputIds.Count == 0)
            throw new NetworkValidationException(NetworkValidationError.MissingOutput,
                "Choose at least one network output.");

        var definitions = graph.Nodes.ToDictionary(node => node.Id);
        var ordered = new List<NetworkNode>();
        var orderedIds = new HashSet<Guid>();

        foreach (var output in graph.OutputIds)
        {
            var traversal = GraphTraversal.Traverse(output, id => definitions[id].Inputs);

            foreach (var id in traversal)
            {
                if (orderedIds.Contains(id))
                    continue;

                var node = definitions[id];

                if (node.Inputs.Any(input => !orderedIds.Contains(input)))
                    throw new NetworkValidationException(NetworkValidationError.Cycle,
                        "Network connections contain a cycle.");

                orderedIds.Add(id);
                ordered.Add(node);
            }
        }

        if (ordered.Count != definitions.Count)
            throw new NetworkValidationException(NetworkValidationError.DisconnectedNode,
                "Every node must be connected to at least one output.");

        Inputs = ordered.Where(node => node.Kind == NetworkNodeKind.Input).ToList().AsReadOnly();

        if (Inputs.Count == 0)
            throw new NetworkValidationException(NetworkValidationError.MissingInput,
                "The network requires at least one input node.");

        Outputs = Array.AsReadOnly(graph.OutputIds.Select(id => definitions[id]).ToArray());
        Nodes = ordered.AsReadOnly();

        foreach (var node in Nodes)
        {
            _shapes[node.Id] = node.Kind == NetworkNodeKind.Operation
                ? Array.AsReadOnly(NetworkOperations.InferShape(
                    node.Operation!.Value,
                    [.. node.Inputs.Select(id => _shapes[id].ToArray())],
                    node.Options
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
    public Tensor Forward(Tensor input)
    {
        var inputId = InputId;
        var outputId = OutputId;

        return Execute(new Dictionary<Guid, Tensor> { [inputId] = input }, null)[outputId];
    }

    /// <summary>Evaluates all outputs once, reusing shared intermediate calculations.</summary>
    /// <param name="inputs">Exactly one tensor per input node ID, with the node's declared shape.</param>
    public IReadOnlyDictionary<Guid, Tensor> Forward(IReadOnlyDictionary<Guid, Tensor> inputs) => Execute(inputs, null);

    internal IReadOnlyDictionary<Guid, Tensor> Execute(
        IReadOnlyDictionary<Guid, Tensor> inputs,
        Dictionary<Tensor, Guid>? sources)
    {
        ValidateBindings(inputs, Inputs, "Input");
        var values = new Dictionary<Guid, Tensor>(_values);
        foreach (var (id, value) in inputs)
            values[id] = value;

        foreach (var node in Nodes)
        {
            if (node.Kind == NetworkNodeKind.Operation)
            {
                var operands = node.Inputs.Select(id => values[id]).ToArray();
                values[node.Id] = NetworkOperations.Evaluate(node.Operation!.Value, operands, node.Options);

                if (sources is not null)
                    AssociateCalculationsWithNode(values[node.Id], node.Id, sources);
            }

            sources?[values[node.Id]] = node.Id;
        }

        return new System.Collections.ObjectModel.ReadOnlyDictionary<Guid, Tensor>(
            Outputs.ToDictionary(node => node.Id, node => values[node.Id]));
    }

    internal void ValidateBindings(IReadOnlyDictionary<Guid, Tensor> values, IReadOnlyList<NetworkNode> nodes,
        string role)
    {
        ArgumentNullException.ThrowIfNull(values);

        if (values.Count != nodes.Count || nodes.Any(node => !values.ContainsKey(node.Id)))
            throw new ArgumentException($"{role} tensors must match the network node IDs exactly.", nameof(values));

        foreach (var node in nodes)
            if (values[node.Id] is not { } value || !value.HasShape(GetShape(node.Id)))
                throw new ArgumentException($"{role} shape does not match node '{node.Name}'.", nameof(values));
    }

    private static void AssociateCalculationsWithNode(
        Tensor output,
        Guid nodeId,
        IReadOnlyDictionary<Tensor, Guid> knownOutputs)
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
