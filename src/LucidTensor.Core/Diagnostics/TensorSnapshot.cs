namespace LucidTensor.Core.Diagnostics;

/// <summary>A read-only copy of a tensor's values and graph connections, independent of the original tensors.</summary>
/// <remarks>Shared tensor references remain shared within a snapshot. Connections may contain cycles.</remarks>
public sealed class TensorSnapshot
{
    /// <summary>An identifier unique within this snapshot graph; it is not stable across captures.</summary>
    public int Id { get; }

    /// <summary>The network node represented by this tensor, or null when no node is associated.</summary>
    public Guid? SourceNodeId { get; }
    /// <summary>The output node whose expected value this tensor represents, or null for other tensors.</summary>
    public Guid? TargetNodeId { get; }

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

    /// <summary>The differentiation steps in execution order, populated only on the root returned by backward capture.</summary>
    public IReadOnlyList<BackwardStepSnapshot> BackwardSteps { get; internal set; } = [];

    internal TensorSnapshot(int id, Tensor tensor, Guid? sourceNodeId = null, Guid? targetNodeId = null)
    {
        Id = id;
        SourceNodeId = sourceNodeId;
        TargetNodeId = targetNodeId;

        // As novas coleções preservam os valores mesmo que o tensor original seja
        // atualizado depois. Os wrappers impedem alterar os dados pela API da foto.
        Shape = Array.AsReadOnly([.. tensor.Shape]);
        Data = Array.AsReadOnly([.. tensor.Data]);
    }
}
