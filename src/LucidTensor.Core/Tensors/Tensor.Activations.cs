using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

public sealed partial class Tensor
{
    private Tensor Map(string name, Func<float, float> transform,
        Func<Tensor, Tensor[]> derivative, OperationOptions? options = null)
    {
        var values = new float[Length];

        for (var index = 0; index < Length; index++)
            values[index] = transform(_data[index]);

        return Record(new Tensor(_shape, values), name, [this], derivative, options);
    }

    /// <summary>Returns the exponential of each element.</summary>
    public Tensor Exp() => Map("Exp", MathF.Exp, gradient => [gradient.MultiplyElements(Exp())]);

    /// <summary>Returns the natural logarithm of each element.</summary>
    public Tensor Log() => Map("Log", MathF.Log, gradient => [gradient / this]);

    /// <summary>Returns the square root of each element.</summary>
    public Tensor Sqrt() => Map("Sqrt", MathF.Sqrt, gradient => [gradient / (2f * Sqrt())]);

    /// <summary>Returns absolute values, choosing a derivative of zero at zero.</summary>
    public Tensor Abs() => Map("Abs", MathF.Abs,
        gradient => [gradient.MultiplyElements(Slope("Sign", value => MathF.Sign(value)))]);

    /// <summary>Returns max(0, x) elementwise, choosing a derivative of zero at zero.</summary>
    public Tensor Relu() => Map("Relu", value => MathF.Max(0, value),
        gradient => [gradient.MultiplyElements(Slope("ReluSlope", value => value > 0 ? 1 : 0))]);

    /// <summary>Applies a configurable nonnegative slope to negative elements; at zero uses that slope.</summary>
    public Tensor LeakyRelu(float negativeSlope = .01f)
    {
        if (!float.IsFinite(negativeSlope) || negativeSlope < 0)
            throw new ArgumentOutOfRangeException(nameof(negativeSlope));

        var options = new OperationOptions(NegativeSlope: negativeSlope);

        return Map("LeakyRelu", value => value > 0 ? value : negativeSlope * value,
            gradient => [gradient.MultiplyElements(Slope("LeakyReluSlope", value => value > 0 ? 1 : negativeSlope, options))],
            options);
    }

    /// <summary>Returns a numerically stable logistic sigmoid for each element.</summary>
    public Tensor Sigmoid() => Map("Sigmoid", Logistic,
        gradient => [gradient.MultiplyElements(Slope("SigmoidSlope", value =>
        {
            var exponential = Math.Exp(-Math.Abs((double)value));

            return (float)(exponential / ((1 + exponential) * (1 + exponential)));
        }))]);

    /// <summary>Returns the hyperbolic tangent of each element.</summary>
    public Tensor Tanh() => Map("Tanh", MathF.Tanh,
        gradient => [gradient.MultiplyElements(Slope("TanhSlope", value =>
        {
            var exponential = Math.Exp(-2 * Math.Abs((double)value));

            return (float)(4 * exponential / ((1 + exponential) * (1 + exponential)));
        }))]);

    /// <summary>Normalizes finite scores into probabilities independently along the chosen axis.</summary>
    /// <param name="axis">The zero-based dimension; negative values count from the final dimension.</param>
    /// <exception cref="InvalidOperationException">This tensor contains nonfinite scores.</exception>
    public Tensor Softmax(int axis = -1)
    {
        axis = NormalizeAxis(_shape, axis);
        var values = new float[Length];
        var classes = _shape[axis];
        var stride = AxisStride(_shape, axis);

        for (var group = 0; group < Length / classes; group++)
        {
            var start = group / stride * classes * stride + group % stride;
            var maximum = float.NegativeInfinity;

            for (var item = 0; item < classes; item++)
            {
                var value = _data[start + item * stride];

                if (!float.IsFinite(value))
                    throw new InvalidOperationException("Softmax requires finite scores.");

                maximum = MathF.Max(maximum, value);
            }

            double sum = 0;

            for (var item = 0; item < classes; item++)
                sum += Math.Exp((double)_data[start + item * stride] - maximum);

            for (var item = 0; item < classes; item++)
                values[start + item * stride] = (float)(Math.Exp((double)_data[start + item * stride] - maximum) / sum);
        }

        var result = new Tensor(_shape, values);
        var options = new OperationOptions(Axis: axis);

        return Record(result, "Softmax", [this], gradient => [result.SoftmaxGradient(gradient, axis)], options);
    }

    private Tensor SoftmaxGradient(Tensor incoming, int axis)
    {
        var values = new float[Length];
        var classes = _shape[axis];
        var stride = AxisStride(_shape, axis);

        for (var group = 0; group < Length / classes; group++)
        {
            var start = group / stride * classes * stride + group % stride;
            double weighted = 0;

            for (var item = 0; item < classes; item++)
            {
                var index = start + item * stride;
                weighted += (double)_data[index] * incoming._data[index];
            }

            for (var item = 0; item < classes; item++)
            {
                var index = start + item * stride;
                values[index] = (float)(_data[index] * (incoming._data[index] - weighted));
            }
        }

        var result = new Tensor(_shape, values);
        SnapshotBuilder.Record(result, "SoftmaxGradient", [incoming, this], new OperationOptions(Axis: axis));

        return result;
    }

    private Tensor Slope(string name, Func<float, float> transform, OperationOptions? options = null)
    {
        var values = new float[Length];

        for (var index = 0; index < Length; index++)
            values[index] = transform(_data[index]);

        var result = new Tensor(_shape, values);
        SnapshotBuilder.Record(result, name, [this], options);

        return result;
    }

    internal static float Logistic(float value)
    {
        if (value >= 0)
            return 1f / (1f + MathF.Exp(-value));

        var exponential = MathF.Exp(value);

        return exponential / (1f + exponential);
    }

    internal static int NormalizeAxis(IReadOnlyList<int> shape, int axis)
    {
        var normalized = axis < 0 ? axis + shape.Count : axis;

        if (normalized < 0 || normalized >= shape.Count)
            throw new ArgumentOutOfRangeException(nameof(axis), "Axis must identify a tensor dimension.");

        return normalized;
    }

    private static int AxisStride(IReadOnlyList<int> shape, int axis)
    {
        var stride = 1;

        for (var dimension = axis + 1; dimension < shape.Count; dimension++)
            stride *= shape[dimension];

        return stride;
    }
}
