namespace LucidTensor.Core.Diagnostics;

/// <summary>A read-only copy of a tensor's values and graph connections, independent of the original tensors.</summary>
/// <remarks>Shared tensor references remain shared within a snapshot. Connections may contain cycles.</remarks>
public sealed class TensorSnapshot
{
    /// <summary>An identifier unique within this snapshot graph; it is not stable across captures.</summary>
    public int Id { get; }
    /// <summary>The captured dimension sizes. Empty for a scalar.</summary>
    public IReadOnlyList<int> Shape { get; }
    /// <summary>The captured elements in row-major order.</summary>
    public IReadOnlyList<float> Data { get; }
    // O builder preenche as conexões durante a cópia. Para quem recebe a foto,
    // elas são somente leitura e apontam exclusivamente para outros snapshots.
    /// <summary>The captured gradient, or null when none was available.</summary>
    /// <remarks>During backward capture, intermediate gradients belong to that call; leaf gradients include prior accumulation.</remarks>
    public TensorSnapshot? Grad { get; internal set; }
    /// <summary>The captured creating operation, or null when no operation was available.</summary>
    public OperationSnapshot? Creator { get; internal set; }

    internal TensorSnapshot(int id, Tensor tensor)
    {
        Id = id;

        // As novas coleções preservam os valores mesmo que o tensor original seja
        // atualizado depois. Os wrappers impedem alterar os dados pela API da foto.
        Shape = Array.AsReadOnly([.. tensor.Shape]);
        Data = Array.AsReadOnly([.. tensor.Data]);
    }
}

/// <summary>The name and operands of a captured operation.</summary>
public sealed class OperationSnapshot
{
    /// <summary>The operation name, such as Add or MatMul.</summary>
    public string Name { get; }
    /// <summary>The captured operands in operation order, preserving repeated references.</summary>
    public IReadOnlyList<TensorSnapshot> Inputs { get; }

    /// <summary>The snapshot ID of the forward output whose differentiation produced this operation, or null when no association applies.</summary>
    public int? ForwardTensorId { get; }

    internal OperationSnapshot(string name, TensorSnapshot[] inputs, int? forwardTensorId)
    {
        Name = name;
        Inputs = Array.AsReadOnly(inputs);
        ForwardTensorId = forwardTensorId;
    }
}
