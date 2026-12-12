namespace LucidTensor.Core;

/// <summary>Identifies why a network definition cannot be built.</summary>
public enum NetworkValidationError
{
    /// <summary>No output node is selected.</summary>
    MissingOutput,
    /// <summary>A node has no path to an output.</summary>
    DisconnectedNode,
    /// <summary>The connections contain a cycle.</summary>
    Cycle,
    /// <summary>The network has no input node.</summary>
    MissingInput,
    /// <summary>An operation has the wrong number of operands.</summary>
    InvalidInputCount,
    /// <summary>An operation cannot accept its operands' shapes.</summary>
    IncompatibleShapes,
    /// <summary>An operation has invalid axis or activation options.</summary>
    InvalidOptions
}

/// <summary>Provides structured details about an invalid network definition.</summary>
public sealed class NetworkValidationException : InvalidOperationException
{
    /// <summary>The validation failure, independent of the diagnostic message.</summary>
    public NetworkValidationError Error { get; }

    /// <summary>The operation involved, when the failure concerns an operation.</summary>
    public NetworkOperation? Operation { get; }

    /// <summary>The operand count required by the operation, when applicable.</summary>
    public int? RequiredInputs { get; }

    /// <summary>Independent, read-only copies of incompatible operand shapes.</summary>
    public IReadOnlyList<IReadOnlyList<int>> Shapes { get; }

    internal NetworkValidationException(
        NetworkValidationError error,
        string message,
        NetworkOperation? operation = null,
        int? requiredInputs = null,
        params int[][] shapes) : base(message)
    {
        Error = error;
        Operation = operation;
        RequiredInputs = requiredInputs;
        Shapes = Array.AsReadOnly(shapes
            .Select(shape => (IReadOnlyList<int>)Array.AsReadOnly((int[])shape.Clone()))
            .ToArray());
    }
}
