namespace LucidTensor.Core;

/// <summary>Updates trainable tensors using their stored gradients.</summary>
public interface IOptimizer
{
    /// <summary>The finite, positive scale applied to parameter updates.</summary>
    float LearningRate { get; set; }
    /// <summary>The algorithm identifier stored in training captures.</summary>
    string Name => GetType().Name;
    /// <summary>Applies one update without clearing gradients.</summary>
    void Step(IReadOnlyList<Tensor> parameters);
    /// <summary>Applies an update and returns optional per-parameter state captures, in parameter order.</summary>
    /// <remarks>Custom optimizers may omit details; playback then displays their captured results without inventing a rule.</remarks>
    IReadOnlyList<OptimizerStepDetails?> StepWithSnapshot(IReadOnlyList<Tensor> parameters)
    {
        Step(parameters);

        return [];
    }
}
