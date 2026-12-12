namespace LucidTensor.Core;

/// <summary>Differentiable scalar losses with explicit shape and target validation.</summary>
public static class LossFunctions
{
    /// <summary>Returns the mean squared difference of equally shaped tensors.</summary>
    public static Tensor MeanSquaredError(Tensor prediction, Tensor target)
    {
        ValidateShapes(prediction, target);

        return (prediction - target).Square().Mean();
    }

    /// <summary>Returns the mean absolute difference, choosing a derivative of zero at equality.</summary>
    public static Tensor MeanAbsoluteError(Tensor prediction, Tensor target)
    {
        ValidateShapes(prediction, target);

        return (prediction - target).Abs().Mean();
    }

    /// <summary>Returns the mean Huber loss, quadratic within delta and linear beyond it.</summary>
    public static Tensor Huber(Tensor prediction, Tensor target, float delta = 1f)
    {
        ValidateShapes(prediction, target);

        if (!float.IsFinite(delta) || delta <= 0)
            throw new ArgumentOutOfRangeException(nameof(delta));

        return prediction.HuberLoss(target, delta);
    }

    /// <summary>Returns stable binary cross entropy from unnormalized scores and targets in [0,1].</summary>
    /// <remarks>Do not apply sigmoid before this loss. The mean is over all elements.</remarks>
    public static Tensor BinaryCrossEntropyWithLogits(Tensor logits, Tensor target)
    {
        ValidateShapes(logits, target);

        foreach (var value in target.Data)
            if (!float.IsFinite(value) || value < 0 || value > 1)
                throw new ArgumentException("Binary targets must be finite values in [0,1].", nameof(target));

        return logits.BinaryCrossEntropyLoss(target);
    }

    /// <summary>Returns stable multiclass cross entropy from scores and target probability distributions.</summary>
    /// <remarks>Inputs have identical shapes. Targets sum to one along the class axis. The mean is over the remaining groups.</remarks>
    public static Tensor CrossEntropyWithLogits(Tensor logits, Tensor target, int axis = -1)
    {
        ValidateShapes(logits, target);

        return logits.CrossEntropyLoss(target, axis);
    }

    internal static void ValidateShapes(Tensor prediction, Tensor target)
    {
        ArgumentNullException.ThrowIfNull(prediction);
        ArgumentNullException.ThrowIfNull(target);

        if (!prediction.HasSameShape(target))
            throw new ArgumentException("Prediction and target shapes must match.", nameof(target));
    }
}
