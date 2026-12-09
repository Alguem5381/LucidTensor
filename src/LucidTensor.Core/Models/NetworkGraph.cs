namespace LucidTensor.Core;

/// <summary>Defines a network's nodes and connections for use with <see cref="Build"/>.</summary>
public sealed class NetworkGraph
{
    private readonly List<NetworkNode> _nodes = [];

    /// <summary>The graph identifier shared by networks built from this definition and their training snapshots.</summary>
    public Guid Id { get; } = Guid.NewGuid();
    /// <summary>A revision counter incremented whenever a node is added or the output is selected.</summary>
    public int Version { get; private set; }
    /// <summary>The node definitions in insertion order.</summary>
    public IReadOnlyList<NetworkNode> Nodes => _nodes.AsReadOnly();
    /// <summary>The selected output node's identifier, or null before an output is selected.</summary>
    public Guid? OutputId { get; private set; }

    /// <summary>Adds an input with a fixed shape.</summary>
    /// <param name="name">A nonempty, non-whitespace display name.</param>
    /// <param name="shape">Positive dimension sizes, or no dimensions for a scalar.</param>
    public NetworkNode AddInput(string name, params int[] shape)
    {
        ArgumentNullException.ThrowIfNull(shape);

        return shape.All(dimension => dimension > 0)
            ? Add(new NetworkNode { Name = name, Kind = NetworkNodeKind.Input, Shape = Array.AsReadOnly([.. shape]) })
            : throw new ArgumentException("Input dimensions must be positive.", nameof(shape));
    }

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
            Name = name, Kind = NetworkNodeKind.Operation, Operation = operation, Inputs = GetInputIds(inputs)
        });

    /// <summary>Selects an existing node in this graph as the network output.</summary>
    public void SetOutput(NetworkNode node)
    {
        Find(node.Id);

        OutputId = node.Id;

        Version++;
    }

    /// <summary>Validates the definition and creates a network with independent copies of the initial parameter values.</summary>
    /// <remarks>Later changes to this graph do not change previously built networks.</remarks>
    /// <exception cref="InvalidOperationException">No output is selected, the graph does not have exactly one input, a node is disconnected from the output, or the connections, operand counts, or shapes are invalid.</exception>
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

    private IReadOnlyList<Guid> GetInputIds(NetworkNode[] inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);

        foreach (var input in inputs)
            Find(input.Id);

        return Array.AsReadOnly([.. inputs.Select(input => input.Id)]);
    }

    private NetworkNode Find(Guid id)
        => _nodes.Find(node => node.Id == id)
           ?? throw new ArgumentException("Node does not belong to this graph.");
}
