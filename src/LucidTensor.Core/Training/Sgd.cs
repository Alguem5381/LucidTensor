namespace LucidTensor.Core;

/// <summary>Updates trainable tensors using their stored gradients.</summary>
public interface IOptimizer
{
    /// <summary>The scale applied to parameter updates.</summary>
    float LearningRate { get; set; }
    /// <summary>Applies one update to the supplied parameters using their stored gradients.</summary>
    void Step(IReadOnlyList<Tensor> parameters);
}

/// <summary>Stochastic gradient descent without momentum, updating each parameter by subtracting its gradient times the learning rate.</summary>
public sealed class Sgd : IOptimizer
{
    /// <summary>The finite, positive learning rate used for subsequent updates.</summary>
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

    /// <summary>Creates an optimizer with the specified learning rate.</summary>
    /// <param name="learningRate">A finite, positive value.</param>
    public Sgd(float learningRate = 0.01f) => LearningRate = learningRate;

    /// <summary>Updates the supplied parameter tensors in place without clearing their gradients.</summary>
    /// <param name="parameters">Leaf tensors with finite gradients of exactly the same shape as their values.</param>
    /// <exception cref="InvalidOperationException">A tensor is not a leaf, has no gradient, or has a mismatched shape or non-finite gradient.</exception>
    public void Step(IReadOnlyList<Tensor> parameters)
    {
        // Validar tudo antes de escrever evita atualizar só parte dos parâmetros.
        foreach (var parameter in parameters)
        {
            if (!parameter.IsLeaf ||
                parameter.Grad is not { } gradient ||
                !parameter.HasSameShape(gradient))
                throw new InvalidOperationException("Each parameter needs a gradient of the same shape.");

            foreach (var value in gradient.Data)
                if (!float.IsFinite(value))
                    throw new InvalidOperationException("Parameter gradients must be finite.");
        }

        using var noGrad = Autograd.NoGrad();

        foreach (var parameter in parameters)
            parameter.AddInPlace(parameter.Grad!, -LearningRate);
    }
}

/// <summary>Differentiable functions for comparing network predictions with target values.</summary>
public static class LossFunctions
{
    /// <summary>Returns the mean of the squared elementwise differences as a rank-zero tensor.</summary>
    /// <param name="prediction">The predicted values.</param>
    /// <param name="target">The expected values, with exactly the same shape as the prediction.</param>
    /// <exception cref="ArgumentException">Prediction and target shapes differ; scalar broadcasting is not accepted.</exception>
    public static Tensor MeanSquaredError(Tensor prediction, Tensor target)
    {
        return prediction.HasSameShape(target)
            ? (prediction - target).Square().Mean()
            : throw new ArgumentException("Prediction and target shapes must match.", nameof(target));
    }
}
