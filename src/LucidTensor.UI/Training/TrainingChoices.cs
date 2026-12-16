using LucidTensor.Core;

namespace LucidTensor.UI.Training;

public sealed record LossChoice(LossKind Kind, string Name, string Description)
{
    public bool UsesLogits => Kind is LossKind.BinaryCrossEntropyWithLogits or LossKind.CrossEntropyWithLogits;
}

public enum OptimizerAlgorithm
{
    Sgd,
    Momentum,
    Adam
}
public sealed record OptimizerChoice(OptimizerAlgorithm Algorithm, string Name);

internal static class TrainingChoices
{
    public static IReadOnlyList<LossChoice> Losses { get; } =
    [
        new(LossKind.MeanSquaredError, "Erro quadrático médio (MSE)", "Regressão. Diferenças maiores recebem uma penalização quadrática."),
        new(LossKind.MeanAbsoluteError, "Erro absoluto médio (MAE)", "Regressão. Usa a distância absoluta entre previsão e alvo."),
        new(LossKind.Huber, "Huber", "Regressão. Quadrático perto do alvo e linear para diferenças maiores que delta."),
        new(LossKind.BinaryCrossEntropyWithLogits, "Entropia cruzada binária", "Recebe valores antes da sigmoid e alvos entre 0 e 1. Não aplique sigmoid na saída."),
        new(LossKind.CrossEntropyWithLogits, "Entropia cruzada multiclasse", "Recebe valores antes do Softmax e alvos one-hot. Não aplique Softmax na saída.")
    ];

    public static IReadOnlyList<OptimizerChoice> Optimizers { get; } =
    [
        new(OptimizerAlgorithm.Sgd, "SGD"),
        new(OptimizerAlgorithm.Momentum, "SGD com momentum"),
        new(OptimizerAlgorithm.Adam, "Adam")
    ];
}

public sealed record OptimizerConfiguration(
    OptimizerAlgorithm Algorithm = OptimizerAlgorithm.Sgd,
    float Momentum = .9f,
    float Beta1 = .9f,
    float Beta2 = .999f,
    float Epsilon = 1e-8f)
{
    public IOptimizer Create(float learningRate) => Algorithm switch
    {
        OptimizerAlgorithm.Sgd => new Sgd(learningRate),
        OptimizerAlgorithm.Momentum => new Sgd(learningRate, Momentum),
        OptimizerAlgorithm.Adam => new Adam(learningRate, Beta1, Beta2, Epsilon),
        _ => throw new ArgumentOutOfRangeException(nameof(Algorithm))
    };
}
