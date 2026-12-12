namespace LucidTensor.Core;

/// <summary>Defines and edits a network's nodes and connections for use with <see cref="Build"/>.</summary>
/// <remarks>Edits replace node descriptions while preserving their identifiers. Previously built networks and snapshots remain unchanged.</remarks>
public sealed class NetworkGraph
{
    private readonly List<NetworkNode> _nodes = [];
    private readonly List<Guid> _outputIds = [];

    /// <summary>The graph identifier shared by networks built from this definition and their training snapshots.</summary>
    public Guid Id { get; } = Guid.NewGuid();
    /// <summary>A revision counter incremented whenever a node is added, updated, or removed, or the selected outputs change.</summary>
    public int Version { get; private set; }
    /// <summary>The node definitions in insertion order.</summary>
    public IReadOnlyList<NetworkNode> Nodes => _nodes.AsReadOnly();
    /// <summary>The sole output identifier, or null when there is not exactly one output.</summary>
    public Guid? OutputId => _outputIds.Count == 1 ? _outputIds[0] : null;
    /// <summary>The selected output identifiers in their configured order.</summary>
    public IReadOnlyList<Guid> OutputIds => _outputIds.AsReadOnly();

    /// <summary>Adds an input with a fixed shape.</summary>
    /// <param name="name">A nonempty, non-whitespace display name.</param>
    /// <param name="shape">Positive dimension sizes, or no dimensions for a scalar.</param>
    public NetworkNode AddInput(string name, params int[] shape)
        => Add(new NetworkNode
        {
            Name = name,
            Kind = NetworkNodeKind.Input,
            Shape = CopyInputShape(shape)
        });

    /// <summary>Adds a trainable parameter by copying its initial shape and values.</summary>
    /// <param name="name">A nonempty, non-whitespace display name.</param>
    /// <param name="initialValue">The initial parameter values; later changes to this tensor do not change the definition.</param>
    public NetworkNode AddParameter(string name, Tensor initialValue)
        => AddValue(name, initialValue, NetworkNodeKind.Parameter);

    /// <summary>Adds a constant by copying its shape and values.</summary>
    /// <param name="name">A nonempty, non-whitespace display name.</param>
    /// <param name="value">The constant values; later changes to this tensor do not change the definition.</param>
    public NetworkNode AddConstant(string name, Tensor value)
        => AddValue(name, value, NetworkNodeKind.Constant);

    /// <summary>Adds an operation connected to existing nodes in this graph.</summary>
    /// <param name="name">A nonempty, non-whitespace display name.</param>
    /// <param name="operation">The operation to apply. Operand counts and shapes are validated by <see cref="Build"/>.</param>
    /// <param name="inputs">Operand nodes in operation order; repeated nodes are allowed.</param>
    public NetworkNode AddOperation(string name, NetworkOperation operation, params NetworkNode[] inputs)
        => Add(new NetworkNode
        {
            Name = name,
            Kind = NetworkNodeKind.Operation,
            Operation = operation,
            Inputs = GetInputIds(inputs)
        });

    /// <summary>Replaces the selected outputs with one existing node in this graph.</summary>
    public void SetOutput(NetworkNode node)
    {
        Find(node);

        _outputIds.Clear();
        _outputIds.Add(node.Id);
        Version++;
    }

    /// <summary>Adds a node to the network outputs without changing existing outputs.</summary>
    public void AddOutput(NetworkNode node)
    {
        Find(node);

        if (_outputIds.Contains(node.Id))
            return;

        _outputIds.Add(node.Id);
        Version++;
    }

    /// <summary>Stops exposing a node as an output without removing it from the graph.</summary>
    public void RemoveOutput(NetworkNode node)
    {
        Find(node);

        if (_outputIds.Remove(node.Id))
            Version++;
    }

    /// <summary>Replaces a node's display name and returns its updated definition.</summary>
    /// <param name="node">A node in this graph, identified by its ID.</param>
    /// <param name="name">A nonempty, non-whitespace display name.</param>
    public NetworkNode RenameNode(NetworkNode node, string name)
    {
        var current = Find(node);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);

        return Replace(current with { Name = name });
    }

    /// <summary>Changes an input node's declared dimensions and returns its updated definition.</summary>
    /// <param name="node">An input node in this graph.</param>
    /// <param name="shape">Positive dimension sizes, or no dimensions for a scalar.</param>
    /// <remarks>Compatibility with connected operations is checked by <see cref="Build"/>.</remarks>
    public NetworkNode SetInputShape(NetworkNode node, params int[] shape)
    {
        var current = Find(node);

        if (current.Kind != NetworkNodeKind.Input)
            throw new ArgumentException("Node is not an input.", nameof(node));

        return Replace(current with { Shape = CopyInputShape(shape) });
    }

    /// <summary>Replaces a parameter's initial values or a constant's values and returns its updated definition.</summary>
    /// <param name="node">A parameter or constant node in this graph.</param>
    /// <param name="value">The tensor whose shape and values are copied into the definition.</param>
    /// <remarks>The new values are used by subsequent builds; existing networks keep their current values.</remarks>
    public NetworkNode SetValue(NetworkNode node, Tensor value)
    {
        var current = Find(node);
        ArgumentNullException.ThrowIfNull(value);

        if (current.Kind is not (NetworkNodeKind.Parameter or NetworkNodeKind.Constant))
            throw new ArgumentException("Node is not a parameter or constant.", nameof(node));

        return Replace(current with
        {
            Shape = Array.AsReadOnly([.. value.Shape]),
            Data = Array.AsReadOnly([.. value.Data])
        });
    }

    /// <summary>Changes an operation node's calculation, preserving its connections, and returns its updated definition.</summary>
    /// <param name="node">An operation node in this graph.</param>
    /// <param name="operation">The calculation to apply.</param>
    /// <remarks>Use <see cref="SetInputs"/> to change operands. Operand counts and shapes are checked by <see cref="Build"/>.</remarks>
    public NetworkNode SetOperation(NetworkNode node, NetworkOperation operation)
    {
        var current = Find(node);

        if (current.Kind != NetworkNodeKind.Operation)
            throw new ArgumentException("Node is not an operation.", nameof(node));

        return Replace(current with { Operation = operation });
    }

    /// <summary>Changes the immutable options of an operation node, preserving its connections.</summary>
    /// <remarks>Axis and slope compatibility are checked when building the network.</remarks>
    public NetworkNode SetOperationOptions(NetworkNode node, OperationOptions options)
    {
        var current = Find(node);
        ArgumentNullException.ThrowIfNull(options);

        if (current.Kind != NetworkNodeKind.Operation)
            throw new ArgumentException("Node is not an operation.", nameof(node));

        return Replace(current with { Options = options });
    }

    /// <summary>Replaces an operation node's operand connections and returns its updated definition.</summary>
    /// <param name="node">An operation node in this graph.</param>
    /// <param name="inputs">Existing nodes in this graph in operand order; repeated nodes are allowed.</param>
    /// <remarks>Cycles, operand counts, and shapes are checked by <see cref="Build"/>.</remarks>
    public NetworkNode SetInputs(NetworkNode node, params NetworkNode[] inputs)
    {
        var current = Find(node);

        if (current.Kind != NetworkNodeKind.Operation)
            throw new ArgumentException("Node is not an operation.", nameof(node));

        return Replace(current with { Inputs = GetInputIds(inputs) });
    }

    /// <summary>Removes a node that is not used as an operand by any node in this graph.</summary>
    /// <remarks>Removing a selected output also removes it from <see cref="OutputIds"/>. At least one output must remain before building.</remarks>
    /// <exception cref="InvalidOperationException">A node still uses this node as an operand.</exception>
    public void RemoveNode(NetworkNode node)
    {
        var current = Find(node);

        if (_nodes.Any(consumer => consumer.Inputs.Contains(current.Id)))
            throw new InvalidOperationException("Disconnect the node from its consumers before removing it.");

        _nodes.Remove(current);

        _outputIds.Remove(current.Id);

        Version++;
    }

    /// <summary>Validates the definition and creates a network with independent copies of the initial parameter values.</summary>
    /// <remarks>Later changes to this graph do not change previously built networks.</remarks>
    /// <exception cref="InvalidOperationException">No output is selected, the graph has no input, a node is disconnected from every output, or the connections, operand counts, or shapes are invalid.</exception>
    public Network Build() => new(this);

    private NetworkNode AddValue(string name, Tensor value, NetworkNodeKind kind)
    {
        ArgumentNullException.ThrowIfNull(value);

        return Add(new NetworkNode
        {
            Name = name,
            Kind = kind,
            Shape = Array.AsReadOnly([.. value.Shape]),
            Data = Array.AsReadOnly([.. value.Data])
        });
    }

    private NetworkNode Add(NetworkNode node)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(node.Name);

        _nodes.Add(node);
        Version++;

        return node;
    }

    private NetworkNode Replace(NetworkNode node)
    {
        var index = _nodes.FindIndex(current => current.Id == node.Id);
        _nodes[index] = node;
        Version++;

        return node;
    }

    private static IReadOnlyList<int> CopyInputShape(int[] shape)
    {
        ArgumentNullException.ThrowIfNull(shape);

        return shape.All(dimension => dimension > 0)
            ? Array.AsReadOnly([.. shape])
            : throw new ArgumentException("Input dimensions must be positive.", nameof(shape));
    }

    private IReadOnlyList<Guid> GetInputIds(NetworkNode[] inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);

        foreach (var input in inputs)
            Find(input);

        return Array.AsReadOnly([.. inputs.Select(input => input.Id)]);
    }

    private NetworkNode Find(NetworkNode node)
    {
        ArgumentNullException.ThrowIfNull(node);

        return _nodes.Find(current => current.Id == node.Id)
               ?? throw new ArgumentException("Node does not belong to this graph.", nameof(node));
    }
}
