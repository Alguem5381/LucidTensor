namespace LucidTensor.Core;

/// <summary>Independent output values and their losses, evaluated without a parameter update.</summary>
public sealed record PredictionEvaluation(
    IReadOnlyDictionary<Guid, Tensor> Outputs,
    IReadOnlyDictionary<Guid, float> Losses)
{
    /// <summary>The sum of output losses, using the same convention as training.</summary>
    public float TotalLoss => Losses.Values.Sum();
}
