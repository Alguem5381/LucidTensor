using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;

using LucidTensor.UI.Validators;

namespace LucidTensor.UI.Training;

public partial class OptimizerSettingsViewModel : ObservableObject
{
    public IReadOnlyList<OptimizerChoice> Choices => TrainingChoices.Optimizers;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasMomentum), nameof(HasMoments), nameof(Description))]
    public partial OptimizerChoice Selected { get; set; } = TrainingChoices.Optimizers[0];

    [ObservableProperty]
    public partial string Momentum { get; set; } = "0.9";

    [ObservableProperty]
    public partial string Beta1 { get; set; } = "0.9";

    [ObservableProperty]
    public partial string Beta2 { get; set; } = "0.999";

    [ObservableProperty]
    public partial string Epsilon { get; set; } = "0.00000001";

    public bool HasMomentum => Selected.Algorithm == OptimizerAlgorithm.Momentum;
    public bool HasMoments => Selected.Algorithm == OptimizerAlgorithm.Adam;
    public string Description => Selected.Algorithm switch
    {
        OptimizerAlgorithm.Momentum => "Acumula uma velocidade a partir dos gradientes anteriores. Ela é preservada ao continuar o treino.",
        OptimizerAlgorithm.Adam => "Combina médias dos gradientes e de seus quadrados, corrigindo o início dessas estimativas.",
        _ => "Atualiza cada parâmetro subtraindo o gradiente multiplicado pela taxa de aprendizagem."
    };

    public OptimizerConfiguration Read() => new(Selected.Algorithm,
        HasMomentum ? ReadFactor(Momentum, "Momentum") : .9f,
        HasMoments ? ReadFactor(Beta1, "Beta 1") : .9f,
        HasMoments ? ReadFactor(Beta2, "Beta 2") : .999f,
        HasMoments ? ReadPositive(Epsilon, "Epsilon") : 1e-8f);

    public void Apply(OptimizerConfiguration configuration)
    {
        Selected = Choices.First(choice => choice.Algorithm == configuration.Algorithm);
        Momentum = configuration.Momentum.ToString(CultureInfo.InvariantCulture);
        Beta1 = configuration.Beta1.ToString(CultureInfo.InvariantCulture);
        Beta2 = configuration.Beta2.ToString(CultureInfo.InvariantCulture);
        Epsilon = configuration.Epsilon.ToString(CultureInfo.InvariantCulture);
    }

    private static float ReadFactor(string text, string name)
    {
        var value = ReadNumber(text, name);

        if (value < 0 || value >= 1)
            throw new ArgumentException($"{name} deve ser maior ou igual a zero e menor que 1.");

        return value;
    }

    private static float ReadPositive(string text, string name)
    {
        var value = ReadNumber(text, name);

        if (value <= 0)
            throw new ArgumentException($"{name} deve ser maior que zero.");

        return value;
    }

    private static float ReadNumber(string text, string name)
        => FiniteNumberAttribute.TryParse(text, out var value)
            ? value
            : throw new ArgumentException($"{name} deve ser um número finito.");
}
