namespace LucidTensor.Core.Diagnostics;

/// <summary>The name and operands of a captured operation.</summary>
public sealed class OperationSnapshot
{
    /// <summary>The operation name, such as Add or MatMul.</summary>
    public string Name { get; }

    /// <summary>The captured operands in operation order, preserving repeated references.</summary>
    public IReadOnlyList<TensorSnapshot> Inputs { get; }

    /// <summary>The snapshot ID of the forward output whose differentiation produced this operation, or null when no association applies.</summary>
    public int? ForwardTensorId { get; }

    /// <summary>The network node associated with this calculation, or null when unknown.</summary>
    public Guid? SourceNodeId { get; }

    /// <summary>The immutable options used by this calculation.</summary>
    public OperationOptions Options { get; }

    internal OperationSnapshot(
        string name,
        TensorSnapshot[] inputs,
        int? forwardTensorId,
        Guid? sourceNodeId = null,
        OperationOptions? options = null)
    {
        Name = name;
        Options = options ?? OperationOptions.Default;
        Inputs = Array.AsReadOnly(inputs);
        ForwardTensorId = forwardTensorId;
        SourceNodeId = sourceNodeId;
    }
}
