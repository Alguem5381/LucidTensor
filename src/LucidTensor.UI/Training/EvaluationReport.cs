namespace LucidTensor.UI.Training;

public sealed record PredictionPoint(double Expected, double Predicted);

public sealed record OutputMetrics(
    double Loss,
    double? Accuracy,
    double? MeanAbsoluteError,
    double? RootMeanSquaredError,
    int[,]? Confusion,
    IReadOnlyList<PredictionPoint> Predictions);

public sealed record EvaluationReport(int Count, double Loss, IReadOnlyDictionary<Guid, OutputMetrics> Outputs)
{
    // Epoch curves retain scalar metrics; only the latest report needs matrices and prediction samples.
    public EvaluationReport WithoutDetails() => this with
    {
        Outputs = Outputs.ToDictionary(pair => pair.Key, pair => pair.Value with { Confusion = null, Predictions = [] })
    };
}

public sealed record EpochEvaluation(int Epoch, EvaluationReport Training, EvaluationReport? Validation);
