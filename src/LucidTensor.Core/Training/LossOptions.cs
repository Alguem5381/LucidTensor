namespace LucidTensor.Core;

/// <summary>The built-in scalar training objectives.</summary>
public enum LossKind
{
    /// <summary>Mean squared elementwise differences.</summary>
    MeanSquaredError,
    /// <summary>Mean absolute elementwise differences.</summary>
    MeanAbsoluteError,
    /// <summary>Quadratic differences within delta and linear differences outside it.</summary>
    Huber,
    /// <summary>Independent binary cross entropy from raw scores.</summary>
    BinaryCrossEntropyWithLogits,
    /// <summary>Multiclass cross entropy from raw scores and target distributions.</summary>
    CrossEntropyWithLogits
}

/// <summary>Immutable loss configuration for a network output.</summary>
public sealed record LossOptions(LossKind Kind = LossKind.MeanSquaredError, float Delta = 1f, int Axis = -1)
{
    /// <summary>Computes the configured scalar loss and validates its targets.</summary>
    public Tensor Evaluate(Tensor prediction, Tensor target) => Kind switch
    {
        LossKind.MeanSquaredError => LossFunctions.MeanSquaredError(prediction, target),
        LossKind.MeanAbsoluteError => LossFunctions.MeanAbsoluteError(prediction, target),
        LossKind.Huber => LossFunctions.Huber(prediction, target, Delta),
        LossKind.BinaryCrossEntropyWithLogits => LossFunctions.BinaryCrossEntropyWithLogits(prediction, target),
        LossKind.CrossEntropyWithLogits => LossFunctions.CrossEntropyWithLogits(prediction, target, Axis),
        _ => throw new ArgumentOutOfRangeException(nameof(Kind))
    };
}
