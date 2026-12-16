namespace LucidTensor.IO.Datasets;

/// <summary>The interpretation of an output for evaluation, independent of the training loss.</summary>
public enum PredictionKind
{
    Regression,
    Classification
}

/// <summary>Whether classification predictions are probabilities or unnormalized scores.</summary>
public enum PredictionValues
{
    Probabilities,
    Logits
}

/// <summary>Evaluation metadata for one network output.</summary>
/// <remarks>Classification expects a one-hot vector, or a scalar binary target encoded as zero or one.</remarks>
public sealed record PredictionTask(Guid OutputId, PredictionKind Kind, IReadOnlyList<string>? ClassLabels = null,
    PredictionValues Values = PredictionValues.Probabilities);
