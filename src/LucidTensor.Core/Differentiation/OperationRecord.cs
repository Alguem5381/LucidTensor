namespace LucidTensor.Core;

/// <summary>A recorded operation and the inputs used to compute its derivatives.</summary>
public sealed class OperationRecord
{
    private Func<Tensor, Tensor[]>? _propagateGradient;
    private readonly int[] _versions;

    /// <summary>The operation name, such as Add or MatMul.</summary>
    public string Name { get; }
    /// <summary>The network node that produced this calculation, or null when unknown.</summary>
    public Guid? SourceNodeId { get; internal set; }
    /// <summary>The operands in operation order, including constants and repeated references. Empty after release.</summary>
    public IReadOnlyList<Tensor> Inputs { get; private set; }
    /// <summary>Whether the saved inputs and derivative have been discarded, preventing another backward pass.</summary>
    public bool IsReleased => _propagateGradient is null;

    /// <summary>The immutable options used by the forward calculation.</summary>
    public OperationOptions Options { get; }

    internal OperationRecord(string name, Tensor[] inputs, Func<Tensor, Tensor[]> propagateGradient,
        OperationOptions? options = null)
    {
        Name = name;
        Options = options ?? OperationOptions.Default;
        Inputs = Array.AsReadOnly(inputs);

        _versions = [.. inputs.Select(input => input.Version)];
        _propagateGradient = propagateGradient;
    }

    internal void Validate()
    {
        if (IsReleased)
            throw new InvalidOperationException(
                "This graph was released. Run a new forward or use retainGraph: " +
                "true on the first backward.");

        if (Inputs.Where((tensor, index) => tensor.Version != _versions[index]).Any())
        {
            throw new InvalidOperationException(
                $"An input saved by {Name} was modified after forward. " +
                $"Finish backward before updating parameters.");
        }
    }

    internal Tensor[] PropagateGradient(Tensor outputGradient)
        => _propagateGradient!(outputGradient);

    internal void Release()
    {
        _propagateGradient = null;
        Inputs = [];
    }
}
