namespace LucidTensor.Core;

/// <summary>Stochastic gradient descent, optionally retaining momentum between updates.</summary>
public sealed class Sgd : IOptimizer
{
    private readonly Dictionary<Tensor, (Tensor Velocity, long Step)> _states = [];

    /// <inheritdoc/>
    public float LearningRate
    {
        get;
        set
        {
            if (!float.IsFinite(value) || value <= 0)
                throw new ArgumentOutOfRangeException(nameof(value), "Learning rate must be finite and positive.");

            field = value;
        }
    }

    /// <summary>The momentum factor in [0,1). Zero preserves ordinary SGD.</summary>
    public float Momentum { get; }
    /// <inheritdoc/>
    public string Name => Momentum == 0 ? "Sgd" : "SgdMomentum";

    /// <summary>Creates SGD with a positive learning rate and an optional momentum factor in [0,1).</summary>
    public Sgd(float learningRate = .01f, float momentum = 0)
    {
        if (!float.IsFinite(momentum) || momentum < 0 || momentum >= 1)
            throw new ArgumentOutOfRangeException(nameof(momentum));

        LearningRate = learningRate;
        Momentum = momentum;
    }

    /// <inheritdoc/>
    public void Step(IReadOnlyList<Tensor> parameters)
        => OptimizerStep.Run(parameters, LearningRate, false, Propose);

    /// <inheritdoc/>
    public IReadOnlyList<OptimizerStepDetails?> StepWithSnapshot(IReadOnlyList<Tensor> parameters)
        => OptimizerStep.Run(parameters, LearningRate, true, Propose);

    private OptimizerProposal Propose(Tensor parameter, Tensor gradient, bool capture)
    {
        if (Momentum == 0)
            return new OptimizerProposal(gradient);

        _states.TryGetValue(parameter, out var previous);
        var velocity = previous.Velocity ?? new Tensor(parameter.Shape.ToArray(), new float[parameter.Length]);
        var next = Momentum * velocity + gradient;
        var step = previous.Step + 1;
        var details = capture
            ? new OptimizerStepDetails(step, new() { ["Momentum"] = Momentum },
                new()
                {
                    ["PreviousVelocity"] = velocity.Data.ToArray().Select(value => (double)value).ToArray(),
                    ["Velocity"] = next.Data.ToArray().Select(value => (double)value).ToArray()
                })
            : null;

        return new OptimizerProposal(next, () => _states[parameter] = (next, step), details);
    }
}
