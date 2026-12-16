using System.Collections.ObjectModel;

using LucidTensor.Core;
using LucidTensor.IO.Datasets;

namespace LucidTensor.UI.Training;

// Evaluates a fixed set of parameters; it never trains or captures playback steps.
internal static class NetworkEvaluator
{
    public static EvaluationReport Evaluate(
        TrainingSession session,
        IReadOnlyList<TrainingExample> examples,
        IReadOnlyList<PredictionTask> tasks,
        CancellationToken cancellationToken)
    {
        if (examples.Count == 0)
            throw new ArgumentException("Evaluation requires examples.", nameof(examples));

        var accumulators = tasks.ToDictionary(task => task.OutputId, task =>
            task.Kind == PredictionKind.Classification
                ? (MetricAccumulator)new ClassificationAccumulator(task.ClassLabels!.Count, task.Values)
                : new RegressionAccumulator(examples.Count * (long)examples[0].Targets[task.OutputId].Data.Length));
        var loss = 0d;

        foreach (var example in examples)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var evaluation = session.Evaluate(example);
            loss += evaluation.TotalLoss;

            foreach (var task in tasks)
                accumulators[task.OutputId].Add(
                    evaluation.Losses[task.OutputId],
                    example.Targets[task.OutputId].Data,
                    evaluation.Outputs[task.OutputId].Data);
        }

        var outputs = accumulators.ToDictionary(pair => pair.Key, pair => pair.Value.Complete(examples.Count));

        return new EvaluationReport(examples.Count, loss / examples.Count,
            new ReadOnlyDictionary<Guid, OutputMetrics>(outputs));
    }

    private abstract class MetricAccumulator
    {
        protected double Loss;
        public abstract void Add(float loss, ReadOnlySpan<float> expected, ReadOnlySpan<float> predicted);
        public abstract OutputMetrics Complete(int count);
    }

    private sealed class RegressionAccumulator(long elements) : MetricAccumulator
    {
        private double _absoluteError;
        private double _squaredError;
        private long _elements;
        private readonly long _sampleStride = Math.Max(1, (elements + 1999) / 2000);
        private readonly List<PredictionPoint> _points = [];

        public override void Add(float loss, ReadOnlySpan<float> expected, ReadOnlySpan<float> predicted)
        {
            Loss += loss;

            for (var index = 0; index < expected.Length; index++)
            {
                var difference = (double)predicted[index] - expected[index];

                if (!double.IsFinite(difference))
                    throw new InvalidOperationException("Evaluation produced a nonfinite prediction.");

                _absoluteError += Math.Abs(difference);
                _squaredError += difference * difference;

                if (_elements % _sampleStride == 0)
                    _points.Add(new PredictionPoint(expected[index], predicted[index]));

                _elements++;
            }
        }

        public override OutputMetrics Complete(int count) => new(Loss / count, null,
            _absoluteError / _elements, Math.Sqrt(_squaredError / _elements), null, _points.AsReadOnly());
    }

    private sealed class ClassificationAccumulator(int classes, PredictionValues values) : MetricAccumulator
    {
        private readonly int[,] _confusion = new int[classes, classes];
        private int _correct;

        public override void Add(float loss, ReadOnlySpan<float> expected, ReadOnlySpan<float> predicted)
        {
            Loss += loss;
            var actual = ClassOf(expected, .5f);
            var prediction = ClassOf(predicted, values == PredictionValues.Logits ? 0 : .5f);
            _confusion[actual, prediction]++;

            if (actual == prediction)
                _correct++;
        }

        private static int ClassOf(ReadOnlySpan<float> values, float threshold)
        {
            if (values.Length == 1)
            {
                if (!float.IsFinite(values[0]))
                    throw new InvalidOperationException("Evaluation produced a nonfinite prediction.");

                return values[0] >= threshold ? 1 : 0;
            }

            var largest = 0;

            for (var index = 0; index < values.Length; index++)
            {
                if (!float.IsFinite(values[index]))
                    throw new InvalidOperationException("Evaluation produced a nonfinite prediction.");

                if (values[index] > values[largest])
                    largest = index;
            }

            return largest;
        }

        public override OutputMetrics Complete(int count)
            => new(Loss / count, (double)_correct / count, null, null, _confusion, []);
    }
}
