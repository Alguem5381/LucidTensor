using static LucidTensor.Core.NetworkOperation;

namespace LucidTensor.Core;

/// <summary>Describes the operations supported by network nodes.</summary>
public static class NetworkOperations
{
    /// <summary>Returns the number of operands required by an operation.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The operation is not supported.</exception>
    public static int GetInputCount(NetworkOperation operation) => operation switch
    {
        Square or Transpose or Sum or Mean or Relu or LeakyRelu or Sigmoid or Tanh or Softmax => 1,
        Add or Subtract or MultiplyElements or Divide or MatMul or Dot => 2,
        _ => throw new ArgumentOutOfRangeException(nameof(operation))
    };

    internal static Tensor Evaluate(NetworkOperation operation, Tensor[] inputs, OperationOptions options) => operation switch
    {
        Add => inputs[0] + inputs[1],
        Subtract => inputs[0] - inputs[1],
        MultiplyElements => inputs[0].MultiplyElements(inputs[1]),
        Divide => inputs[0] / inputs[1],
        MatMul => inputs[0] * inputs[1],
        Square => inputs[0].Square(),
        Transpose => inputs[0].Transpose(),
        Dot => inputs[0].Dot(inputs[1]),
        Sum => inputs[0].Sum(),
        Mean => inputs[0].Mean(),
        Relu => inputs[0].Relu(),
        LeakyRelu => inputs[0].LeakyRelu(options.NegativeSlope),
        Sigmoid => inputs[0].Sigmoid(),
        Tanh => inputs[0].Tanh(),
        Softmax => inputs[0].Softmax(options.Axis),
        _ => throw new ArgumentOutOfRangeException(nameof(operation))
    };

    internal static int[] InferShape(NetworkOperation operation, int[][] inputs, OperationOptions? options = null)
    {
        var inputCount = GetInputCount(operation);

        if (inputs.Length != inputCount)
            throw new NetworkValidationException(
                NetworkValidationError.InvalidInputCount,
                $"{operation} requires {inputCount} inputs.",
                operation,
                inputCount
            );

        options ??= OperationOptions.Default;

        if (operation == LeakyRelu && (!float.IsFinite(options.NegativeSlope) || options.NegativeSlope < 0) ||
            operation == Softmax && (inputs[0].Length == 0 || options.Axis < -inputs[0].Length || options.Axis >= inputs[0].Length))
            throw new NetworkValidationException(NetworkValidationError.InvalidOptions,
                "Activation options do not match this operation or shape.", operation);

        return operation switch
        {
            Square or Relu or LeakyRelu or Sigmoid or Tanh or Softmax => [.. inputs[0]],
            Sum or Mean => [],
            Transpose => InferTransposeShape(inputs[0]),
            Dot => InferDotShape(inputs[0], inputs[1]),
            MatMul => InferMatrixProductShape(inputs[0], inputs[1]),
            Add or Subtract or MultiplyElements or Divide => InferElementwiseShape(operation, inputs[0], inputs[1]),
            _ => throw new ArgumentOutOfRangeException(nameof(operation))
        };
    }

    private static int[] InferTransposeShape(int[] shape)
        => shape.Length == 2
            ? [shape[1], shape[0]]
            : throw InvalidShape(Transpose, shape);

    private static int[] InferDotShape(int[] left, int[] right) =>
        left.Length == 1 &&
        right.Length == 1 &&
        left[0] == right[0]
            ? []
            : throw InvalidShape(Dot, left, right);

    private static int[] InferMatrixProductShape(int[] left, int[] right)
    {
        if (left.Length == 0 || right.Length == 0)
            return InferElementwiseShape(MatMul, left, right);

        return left.Length == 2 &&
               right.Length == 2 &&
               left[1] == right[0]
            ? [left[0], right[1]]
            : throw InvalidShape(MatMul, left, right);
    }

    private static int[] InferElementwiseShape(NetworkOperation operation, int[] left, int[] right)
    {
        if (left.Length == 0)
            return [.. right];

        if (right.Length == 0 || TensorShapes.AreEqual(left, right))
            return [.. left];

        throw InvalidShape(operation, left, right);
    }

    private static NetworkValidationException InvalidShape(NetworkOperation operation, params int[][] shapes)
    {
        var descriptions = shapes.Select(shape => $"[{string.Join(",", shape)}]");

        return new NetworkValidationException(
            NetworkValidationError.IncompatibleShapes,
            $"Incompatible shapes for {operation}: {string.Join(" and ", descriptions)}.",
            operation,
            shapes: shapes
        );
    }
}
