using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;

using LucidTensor.Core;
using LucidTensor.UI.Validators;

namespace LucidTensor.UI.Construction;

public partial class OperationSettingsViewModel : ObservableObject
{
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasAxis), nameof(HasNegativeSlope))]
    public partial NetworkOperation Operation { get; set; }

    [ObservableProperty]
    public partial string Axis { get; set; } = "-1";

    [ObservableProperty]
    public partial string NegativeSlope { get; set; } = "0.01";

    public bool HasAxis => Operation == NetworkOperation.Softmax;
    public bool HasNegativeSlope => Operation == NetworkOperation.LeakyRelu;

    public OperationOptions Read()
    {
        var axis = -1;
        var slope = .01f;

        if (HasAxis && !int.TryParse(Axis, out axis))
            throw new ArgumentException("A dimensão do Softmax deve ser um inteiro. Use −1 para a última dimensão.");

        if (HasNegativeSlope && (!FiniteNumberAttribute.TryParse(NegativeSlope, out slope) || slope < 0))
            throw new ArgumentException("A inclinação negativa deve ser um número finito maior ou igual a zero.");

        return new OperationOptions(axis, slope);
    }

    public void Load(NetworkNode node)
    {
        Operation = node.Operation ?? NetworkOperation.Add;
        Axis = node.Options.Axis.ToString(CultureInfo.InvariantCulture);
        NegativeSlope = node.Options.NegativeSlope.ToString("G", CultureInfo.InvariantCulture);
    }
}
