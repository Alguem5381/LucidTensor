namespace LucidTensor.Core;

/// <summary>A read-only node definition whose identifier links network structure to captured calculations.</summary>
/// <remarks>Graph edits return replacement descriptions. Previously returned instances keep their values and can still identify the node by ID.</remarks>
public sealed record NetworkNode
{
    /// <summary>The node identifier preserved in built networks and their training snapshots.</summary>
    public Guid Id { get; internal init; } = Guid.NewGuid();
    /// <summary>The display name; use <see cref="Id"/> to distinguish nodes with the same name.</summary>
    public string Name { get; internal init; } = "";
    /// <summary>Whether this node is an input, parameter, constant, or operation.</summary>
    public NetworkNodeKind Kind { get; internal init; }
    /// <summary>The operation to apply, or null for other node kinds.</summary>
    public NetworkOperation? Operation { get; internal init; }
    /// <summary>The operand node identifiers in operation order. Empty for other node kinds.</summary>
    public IReadOnlyList<Guid> Inputs { get; internal init; } = [];
    /// <summary>The declared dimensions for inputs, parameters, and constants. Empty for scalars and operation nodes.</summary>
    /// <remarks>Use <see cref="Network.GetShape"/> to obtain an operation node's inferred shape.</remarks>
    public IReadOnlyList<int> Shape { get; internal init; } = [];
    /// <summary>The copied initial parameter or constant values in row-major order. Empty for inputs and operations.</summary>
    /// <remarks>Use <see cref="Network.GetParameter"/> for a parameter's current trained values.</remarks>
    public IReadOnlyList<float> Data { get; internal init; } = [];

    /// <summary>The immutable configuration used by parameterized operations.</summary>
    public OperationOptions Options { get; internal init; } = OperationOptions.Default;

    internal NetworkNode() { }
}
