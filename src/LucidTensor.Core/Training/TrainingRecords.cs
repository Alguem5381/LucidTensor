using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

/// <summary>An input and expected output for one training step, representing a sample or a batch.</summary>
/// <param name="Input">The input tensor, matching the network's input shape.</param>
/// <param name="Target">The expected output, matching the network's output shape.</param>
public sealed record TrainingExample(
    Tensor Input,
    Tensor Target
);

/// <summary>The loss and optional snapshot recorded for a completed parameter update.</summary>
/// <param name="Number">The one-based step number within the session, including steps executed without capture.</param>
/// <param name="Epoch">The one-based epoch number assigned by <see cref="TrainingSession.TrainEpoch"/>, or null for an individual step.</param>
/// <param name="Loss">The loss measured before the parameter update.</param>
/// <param name="Snapshot">The captured calculations and update, or null when capture was disabled.</param>
public sealed record TrainingStep(
    int Number,
    int? Epoch,
    float Loss,
    TrainingSnapshot? Snapshot
);

/// <summary>A parameter's captured values and gradient for one training update.</summary>
/// <param name="NodeId">The parameter node's identifier in the network definition.</param>
/// <param name="Before">The parameter values before the update.</param>
/// <param name="Gradient">The gradient used for the update.</param>
/// <param name="After">The parameter values after the update, captured independently of the forward and backward graph.</param>
public sealed record ParameterUpdate(
    Guid NodeId,
    TensorSnapshot Before,
    TensorSnapshot Gradient,
    TensorSnapshot After
);
