namespace LucidTensor.Core;

/// <summary>Adam with bias-corrected first and second moment estimates and per-parameter step counts.</summary>
public sealed class Adam : IOptimizer
{
    private readonly Dictionary<Tensor, State> _states = [];

    /// <inheritdoc/>
    public float LearningRate
    {
        get;
        set
        {
            if (!float.IsFinite(value) || value <= 0)
                throw new ArgumentOutOfRangeException(nameof(value));

            field = value;
        }
    }

    /// <summary>The first-moment decay factor in [0,1).</summary>
    public float Beta1 { get; }
    /// <summary>The second-moment decay factor in [0,1).</summary>
    public float Beta2 { get; }
    /// <summary>The finite positive stabilizer added outside the square root.</summary>
    public float Epsilon { get; }

    /// <summary>Creates Adam with a positive learning rate and epsilon and decay factors in [0,1).</summary>
    public Adam(float learningRate = .001f, float beta1 = .9f, float beta2 = .999f, float epsilon = 1e-8f)
    {
        if (!float.IsFinite(beta1) || beta1 < 0 || beta1 >= 1)
            throw new ArgumentOutOfRangeException(nameof(beta1));

        if (!float.IsFinite(beta2) || beta2 < 0 || beta2 >= 1)
            throw new ArgumentOutOfRangeException(nameof(beta2));

        if (!float.IsFinite(epsilon) || epsilon <= 0)
            throw new ArgumentOutOfRangeException(nameof(epsilon));

        LearningRate = learningRate;
        Beta1 = beta1;
        Beta2 = beta2;
        Epsilon = epsilon;
    }

    /// <inheritdoc/>
    public void Step(IReadOnlyList<Tensor> parameters)
        => OptimizerStep.Run(parameters, LearningRate, false, Propose);

    /// <inheritdoc/>
    public IReadOnlyList<OptimizerStepDetails?> StepWithSnapshot(IReadOnlyList<Tensor> parameters)
        => OptimizerStep.Run(parameters, LearningRate, true, Propose);

    private OptimizerProposal Propose(Tensor parameter, Tensor gradient, bool capture)
    {
        _states.TryGetValue(parameter, out var previous);
        var correctedFirst = capture ? new double[parameter.Length] : null;
        var correctedSecond = capture ? new double[parameter.Length] : null;
        var direction = new float[parameter.Length];
        var step = (previous?.Step ?? 0) + 1;
        var firstCorrection = 1 - Math.Pow(Beta1, step);
        var secondCorrection = 1 - Math.Pow(Beta2, step);

        // Double intermediates avoid overflowing g² when a finite float gradient is large.
        var nextFirst = new double[parameter.Length];
        var nextSecond = new double[parameter.Length];

        for (var index = 0; index < parameter.Length; index++)
        {
            var value = (double)gradient.Data[index];
            nextFirst[index] = Beta1 * (previous?.First[index] ?? 0) + (1 - (double)Beta1) * value;
            nextSecond[index] = Beta2 * (previous?.Second[index] ?? 0) + (1 - (double)Beta2) * value * value;
            var mean = nextFirst[index] / firstCorrection;
            var variance = nextSecond[index] / secondCorrection;
            direction[index] = (float)(mean / (Math.Sqrt(variance) + Epsilon));

            if (capture)
            {
                correctedFirst![index] = mean;
                correctedSecond![index] = variance;
            }
        }

        var shape = parameter.Shape.ToArray();
        var details = capture
            ? new OptimizerStepDetails(step,
                new() { ["Beta1"] = Beta1, ["Beta2"] = Beta2, ["Epsilon"] = Epsilon },
                new()
                {
                    ["PreviousFirstMoment"] = previous?.First ?? new double[parameter.Length],
                    ["PreviousSecondMoment"] = previous?.Second ?? new double[parameter.Length],
                    ["FirstMoment"] = nextFirst,
                    ["SecondMoment"] = nextSecond,
                    ["CorrectedFirstMoment"] = correctedFirst!,
                    ["CorrectedSecondMoment"] = correctedSecond!,
                    ["Direction"] = direction.Select(value => (double)value).ToArray()
                })
            : null;

        return new OptimizerProposal(new Tensor(shape, direction),
            () => _states[parameter] = new State(nextFirst, nextSecond, step), details);
    }

    private sealed record State(double[] First, double[] Second, long Step);
}
