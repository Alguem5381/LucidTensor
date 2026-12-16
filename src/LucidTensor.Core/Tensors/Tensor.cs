using System.Globalization;

namespace LucidTensor.Core;

/// <summary>A tensor of single-precision floating-point values with optional gradient tracking.</summary>
public sealed partial class Tensor
{
    private readonly int[] _shape;
    private readonly float[] _data;

    /// <summary>The number of dimensions. A scalar has rank zero.</summary>
    public int Rank => _shape.Length;
    /// <summary>The total number of elements.</summary>
    public int Length => _data.Length;

    /// <summary>The size of each dimension. Empty for a scalar.</summary>
    public ReadOnlySpan<int> Shape => _shape;
    /// <summary>The elements in row-major order.</summary>
    public ReadOnlySpan<float> Data => _data;

    /// <summary>Returns whether this tensor and another tensor have the same dimension sizes in the same order.</summary>
    /// <param name="other">The tensor whose shape is compared.</param>
    public bool HasSameShape(Tensor other)
    {
        ArgumentNullException.ThrowIfNull(other);

        return HasShape(other._shape);
    }

    /// <summary>Returns whether this tensor has exactly the supplied dimension sizes, in order.</summary>
    /// <param name="shape">The expected dimensions, or an empty sequence for a rank-zero scalar.</param>
    public bool HasShape(IReadOnlyList<int> shape)
    {
        ArgumentNullException.ThrowIfNull(shape);

        return TensorShapes.AreEqual(_shape, shape);
    }

    /// <summary>Creates a rank-one tensor by copying a nonempty array.</summary>
    /// <param name="data">The vector elements.</param>
    /// <param name="requiresGrad">Whether to track gradients for this tensor.</param>
    public Tensor(float[]? data, bool requiresGrad = false)
        : this([data?.Length ?? throw new ArgumentNullException(nameof(data))], data, requiresGrad)
    {
    }

    /// <summary>Creates a tensor by copying a rectangular array of floats, preserving its dimensions.</summary>
    /// <param name="data">A nonempty rectangular float array; jagged arrays are not supported.</param>
    /// <param name="requiresGrad">Whether to track gradients for this tensor.</param>
    public Tensor(Array data, bool requiresGrad = false)
        : this(InferShape(data), [.. data.Cast<float>()], requiresGrad)
    {
    }

    /// <summary>Creates a tensor by copying its shape and row-major elements.</summary>
    /// <param name="shape">Positive dimension sizes, or an empty array for a scalar.</param>
    /// <param name="data">Elements whose count equals the product of the dimensions; one element for a scalar.</param>
    /// <param name="requiresGrad">Whether to track gradients for this tensor.</param>
    public Tensor(int[] shape, float[] data, bool requiresGrad = false)
    {
        ArgumentNullException.ThrowIfNull(shape);
        ArgumentNullException.ThrowIfNull(data);

        _shape = [.. shape];

        if (_shape.Any(d => d <= 0))
            throw new ArgumentException("Shape dimensions must be positive.", nameof(shape));

        int expected;

        try
        {
            expected = _shape.Aggregate(1, (product, d) => checked(product * d));
        }
        catch (OverflowException)
        {
            throw new ArgumentException("Shape is too large.", nameof(shape));
        }

        if (expected != data.Length)
            throw new ArgumentException($"Shape requires {expected} elements, received {data.Length}.", nameof(data));

        _data = [.. data];

        RequiresGrad = requiresGrad;
    }

    private static int[] InferShape(Array data)
    {
        ArgumentNullException.ThrowIfNull(data);

        return data.GetType().GetElementType() == typeof(float)
            ? [.. Enumerable.Range(0, data.Rank).Select(data.GetLength)]
            : throw new ArgumentException("Expected a rectangular float array.", nameof(data));
    }

    /// <summary>Creates a rank-zero tensor containing one value.</summary>
    /// <param name="value">The scalar value.</param>
    /// <param name="requiresGrad">Whether to track gradients for this tensor.</param>
    public static Tensor Scalar(float value, bool requiresGrad = false)
        => new([], [value], requiresGrad);

    /// <summary>Returns the only element of a tensor, regardless of rank.</summary>
    /// <exception cref="InvalidOperationException">The tensor has more than one element.</exception>
    public float Item() =>
        Length == 1
            ? _data[0]
            : throw new InvalidOperationException("Item requires exactly one element.");

    /// <summary>Returns the element at the specified zero-based coordinates.</summary>
    /// <param name="indexes">One index per dimension, or no indices for a scalar.</param>
    [System.Runtime.CompilerServices.IndexerName("Element")]
    public float this[params int[] indexes]
    {
        get
        {
            ArgumentNullException.ThrowIfNull(indexes);

            if (indexes.Length != Rank)
                throw new ArgumentException("Provide one index per dimension.", nameof(indexes));

            var offset = 0;

            for (var d = 0; d < Rank; d++)
            {
                if (indexes[d] < 0 || indexes[d] >= _shape[d])
                    throw new ArgumentOutOfRangeException(nameof(indexes));

                offset = offset * _shape[d] + indexes[d];
            }

            return _data[offset];
        }
    }

    /// <inheritdoc/>
    public override string ToString() =>
        $"Tensor([{string.Join(", ", _shape)}], [{string.Join(", ", _data.Select(value => value.ToString("G6", CultureInfo.InvariantCulture)))}])";
}
