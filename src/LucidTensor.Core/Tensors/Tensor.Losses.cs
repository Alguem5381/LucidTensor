using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

public sealed partial class Tensor
{
    internal Tensor HuberLoss(Tensor target, float delta)
    {
        double total = 0;

        for (var index = 0; index < Length; index++)
        {
            var difference = (double)_data[index] - target._data[index];
            var absolute = Math.Abs(difference);
            total += absolute <= delta ? .5 * difference * difference : delta * (absolute - .5 * delta);
        }

        var options = new OperationOptions(Delta: delta);

        return Record(Scalar((float)(total / Length)), "HuberLoss", [this, target], gradient =>
        {
            var local = LossGradient("HuberGradient", target,
                index => (float)(Math.Clamp((double)_data[index] - target._data[index], -delta, delta) / Length), options);
            var contribution = local.MultiplyElements(gradient);

            return [contribution, -contribution];
        }, options);
    }

    internal Tensor BinaryCrossEntropyLoss(Tensor target)
    {
        double total = 0;

        for (var index = 0; index < Length; index++)
        {
            var score = (double)_data[index];
            total += Math.Max(score, 0) - score * target._data[index] + LogOnePlus(Math.Exp(-Math.Abs(score)));
        }

        return Record(Scalar((float)(total / Length)), "BinaryCrossEntropy", [this, target], gradient =>
        [
            LossGradient("BinaryCrossEntropyGradient", target,
                index => StableBinaryGradient(_data[index], target._data[index]) / Length).MultiplyElements(gradient),
            (-this / Length).MultiplyElements(gradient)
        ]);
    }

    internal Tensor CrossEntropyLoss(Tensor target, int axis)
    {
        axis = NormalizeAxis(_shape, axis);
        var classes = _shape[axis];
        var groups = Length / classes;
        var stride = AxisStride(_shape, axis);
        var logProbabilities = new float[Length];
        var logitsGradient = new float[Length];
        double total = 0;

        if (classes < 2)
            throw new ArgumentException("Cross entropy needs at least two classes.", nameof(axis));

        for (var group = 0; group < groups; group++)
        {
            var start = group / stride * classes * stride + group % stride;
            var maximum = float.NegativeInfinity;
            var maximumIndex = start;
            double targetSum = 0;

            for (var item = 0; item < classes; item++)
            {
                var index = start + item * stride;
                var expected = target._data[index];

                if (!float.IsFinite(_data[index]))
                    throw new InvalidOperationException("Cross entropy requires finite scores.");

                if (!float.IsFinite(expected) || expected < 0 || expected > 1)
                    throw new ArgumentException("Target probabilities must be finite and in [0,1].", nameof(target));

                if (_data[index] > maximum)
                {
                    maximum = _data[index];
                    maximumIndex = index;
                }

                targetSum += expected;
            }

            if (Math.Abs(targetSum - 1) > 1e-5)
                throw new ArgumentException("Target probabilities must sum to one along the class axis.", nameof(target));

            double otherExponentials = 0;

            for (var item = 0; item < classes; item++)
            {
                var index = start + item * stride;

                if (index != maximumIndex)
                    otherExponentials += Math.Exp((double)_data[index] - maximum);
            }

            var logSum = LogOnePlus(otherExponentials);

            for (var item = 0; item < classes; item++)
            {
                var index = start + item * stride;
                var logProbability = (double)_data[index] - maximum - logSum;
                logProbabilities[index] = (float)logProbability;
                var expected = target._data[index];
                var difference = index == maximumIndex
                    ? ((targetSum - expected) - expected * otherExponentials) / (1 + otherExponentials)
                    : Math.Exp(logProbability) * targetSum - expected;
                logitsGradient[index] = (float)(difference / groups);
                total -= target._data[index] * logProbability;
            }
        }

        var options = new OperationOptions(Axis: axis);

        return Record(Scalar((float)(total / groups)), "CrossEntropy", [this, target], gradient =>
        [
            LossGradient("CrossEntropyGradient", target,
                index => logitsGradient[index], options).MultiplyElements(gradient),
            LossGradient("CrossEntropyTargetGradient", target,
                index => -logProbabilities[index] / groups, options).MultiplyElements(gradient)
        ], options);
    }

    private static double LogOnePlus(double value)
    {
        var sum = 1 + value;

        // Preserve small positive losses even when adding their exponential to 1 rounds back to 1.
        return sum == 1 ? value : Math.Log(sum) * value / (sum - 1);
    }

    private static float StableBinaryGradient(float score, float target)
    {
        var exponential = Math.Exp(-Math.Abs((double)score));
        var tail = exponential / (1 + exponential);

        return (float)(score >= 0 ? (1 - (double)target) - tail : tail - target);
    }

    private Tensor LossGradient(string name, Tensor target, Func<int, float> value, OperationOptions? options = null)
    {
        var data = new float[Length];

        for (var index = 0; index < Length; index++)
            data[index] = value(index);

        var result = new Tensor(_shape, data);
        SnapshotBuilder.Record(result, name, [this, target], options);

        return result;
    }
}
