using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

public sealed partial class Tensor
{
    private static Tensor Binary(
        Tensor left,
        Tensor right,
        string name,
        Func<float, float, float> forward,
        Func<Tensor, Tensor[]> propagateGradient)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);

        var leftIsScalar = left.Rank == 0;
        var rightIsScalar = right.Rank == 0;
        var shapesAreCompatible = leftIsScalar || rightIsScalar || left.HasSameShape(right);

        if (!shapesAreCompatible)
            throw new ArgumentException("Elementwise shapes must match, except for rank-zero scalars.");

        // O escalar acompanha o shape do outro operando.
        var outputShape = left._shape;

        if (leftIsScalar)
            outputShape = right._shape;

        var outputLength = Math.Max(left.Length, right.Length);
        var outputData = new float[outputLength];

        for (var index = 0; index < outputLength; index++)
        {
            // Um escalar reutiliza seu único elemento em todas as posições.
            var leftIndex = leftIsScalar ? 0 : index;
            var rightIndex = rightIsScalar ? 0 : index;

            var leftValue = left._data[leftIndex];
            var rightValue = right._data[rightIndex];

            outputData[index] = forward(leftValue, rightValue);
        }

        var output = new Tensor(outputShape, outputData);

        return Record(output, name, [left, right], PropagateToInputs);

        Tensor[] PropagateToInputs(Tensor outputGradient)
        {
            var contributions = propagateGradient(outputGradient);

            var leftGradient = ReduceGradientToInput(contributions[0], left);
            var rightGradient = ReduceGradientToInput(contributions[1], right);

            return [leftGradient, rightGradient];
        }
    }

    private static Tensor ReduceGradientToInput(Tensor gradient, Tensor input)
    {
        if (input.Rank == 0 && gradient.Rank != 0)
            return gradient.Sum();

        return gradient;
    }

    /// <summary>Adds elementwise. Shapes must match unless one operand is a rank-zero scalar.</summary>
    public static Tensor operator +(Tensor a, Tensor b)
        => Binary(
            left: a,
            right: b,
            name: "Add",
            forward: (x, y) => x + y,
            propagateGradient: g => [g, g]);

    /// <summary>Subtracts elementwise. Shapes must match unless one operand is a rank-zero scalar.</summary>
    public static Tensor operator -(Tensor a, Tensor b)
        => Binary(
            left: a,
            right: b,
            name: "Subtract",
            forward: (x, y) => x - y,
            propagateGradient: g => [g, -g]);

    /// <summary>Divides elementwise. Shapes must match unless one operand is a rank-zero scalar.</summary>
    public static Tensor operator /(Tensor a, Tensor b)
        => Binary(
            left: a,
            right: b,
            name: "Divide",
            forward: (x, y) => x / y,
            propagateGradient: g => [g / b, DivideDenominatorGradient(g, a, b)]);

    private static Tensor DivideDenominatorGradient(Tensor gradient, Tensor numerator, Tensor denominator)
    {
        var data = new float[gradient.Length];

        for (var index = 0; index < data.Length; index++)
        {
            var left = numerator._data[numerator.Rank == 0 ? 0 : index];
            var right = (double)denominator._data[denominator.Rank == 0 ? 0 : index];

            // Preserve representable gradients when the denominator's square exceeds float's range.
            data[index] = (float)(-(double)gradient._data[index] * left / (right * right));
        }

        var result = new Tensor(gradient._shape, data);
        SnapshotBuilder.Record(result, "DivideGradient", [gradient, numerator, denominator]);

        return result;
    }

    /// <summary>Returns the elementwise product of this tensor and another tensor.</summary>
    /// <param name="other">An operand with the same shape, unless either operand is a rank-zero scalar.</param>
    public Tensor MultiplyElements(Tensor other)
        => Binary(
            left: this,
            right: other,
            name: "MultiplyElements",
            forward: (x, y) => x * y,
            propagateGradient: g => [g.MultiplyElements(other), g.MultiplyElements(this)]);

    /// <summary>Returns the square of each element, preserving the shape.</summary>
    public Tensor Square() => MultiplyElements(this);

    /// <summary>Adds a scalar to every element.</summary>
    public static Tensor operator +(Tensor a, float b) => a + Scalar(b);
    /// <summary>Adds a scalar to every element.</summary>
    public static Tensor operator +(float a, Tensor b) => Scalar(a) + b;

    /// <summary>Subtracts a scalar from every element.</summary>
    public static Tensor operator -(Tensor a, float b) => a - Scalar(b);
    /// <summary>Subtracts every tensor element from a scalar.</summary>
    public static Tensor operator -(float a, Tensor b) => Scalar(a) - b;

    /// <summary>Multiplies every element by a scalar.</summary>
    public static Tensor operator *(Tensor a, float b) => a.MultiplyElements(Scalar(b));
    /// <summary>Multiplies every element by a scalar.</summary>
    public static Tensor operator *(float a, Tensor b) => b * a;

    /// <summary>Divides every element by a scalar.</summary>
    public static Tensor operator /(Tensor a, float b) => a / Scalar(b);
    /// <summary>Divides a scalar by each tensor element.</summary>
    public static Tensor operator /(float a, Tensor b) => Scalar(a) / b;

    /// <summary>Negates every element, preserving the shape.</summary>
    public static Tensor operator -(Tensor a) => a * -1f;
}
