namespace LucidTensor.Core;

/// <summary>Shape-aware uniform initializers for weight matrices multiplied on the right of row vectors.</summary>
public static class TensorInitialization
{
    /// <summary>Initializes an [inputs, outputs] matrix with variance 2/(inputs + outputs).</summary>
    public static Tensor XavierUniform(int inputs, int outputs, Random? random = null)
        => Uniform(inputs, outputs, Math.Sqrt(6d / ((double)inputs + outputs)), random);

    /// <summary>Initializes an [inputs, outputs] matrix with variance 2/inputs, for rectified activations.</summary>
    public static Tensor HeUniform(int inputs, int outputs, Random? random = null)
        => Uniform(inputs, outputs, Math.Sqrt(6d / inputs), random);

    private static Tensor Uniform(int inputs, int outputs, double limit, Random? random)
    {
        if (inputs <= 0 || outputs <= 0 || (long)inputs * outputs > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(inputs), "Weight dimensions must be positive and fit in one array.");

        random ??= Random.Shared;
        var values = new float[inputs * outputs];

        for (var index = 0; index < values.Length; index++)
            values[index] = (float)((random.NextDouble() * 2 - 1) * limit);

        return new Tensor([inputs, outputs], values);
    }
}
