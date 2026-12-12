using System.Collections.ObjectModel;

using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

using LucidTensor.Core;
using LucidTensor.IO.Datasets;
using LucidTensor.UI.Training;
using LucidTensor.UI.Validators;

namespace LucidTensor.UI.Data;

public partial class TensorDataBindingViewModel : ObservableObject
{
    private NetworkNode _node = null!;
    private IReadOnlyList<int>? _shape;

    public Guid NodeId { get; }
    public bool IsTarget { get; }
    public ObservableCollection<FieldSelectionViewModel> Fields { get; } = [];
    public string Name { get; private set; } = "";
    public string ShapeText { get; private set; } = "";
    public bool IsInput => !IsTarget;
    public IReadOnlyList<string> PredictionKinds { get; } = ["Automático", "Regressão", "Classificação"];

    [ObservableProperty]
    public partial string Prediction { get; set; } = "Automático";

    public IReadOnlyList<LossChoice> LossChoices => TrainingChoices.Losses;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsHuber), nameof(IsMulticlass), nameof(UsesLogits))]
    public partial LossChoice SelectedLoss { get; set; } = TrainingChoices.Losses[0];

    [ObservableProperty]
    public partial string HuberDelta { get; set; } = "1";

    [ObservableProperty]
    public partial string ClassAxis { get; set; } = "-1";

    public bool IsHuber => SelectedLoss.Kind == LossKind.Huber;
    public bool IsMulticlass => SelectedLoss.Kind == LossKind.CrossEntropyWithLogits;
    public bool UsesLogits => SelectedLoss.UsesLogits;

    partial void OnSelectedLossChanged(LossChoice value)
    {
        if (value.UsesLogits)
            Prediction = "Classificação";
    }

    public LossOptions ReadLoss()
    {
        var delta = 1f;
        var axis = -1;

        if (IsHuber && (!FiniteNumberAttribute.TryParse(HuberDelta, out delta) || delta <= 0))
            throw new ArgumentException($"{Name}: delta de Huber deve ser um número finito maior que zero.");

        if (IsMulticlass && !int.TryParse(ClassAxis, out axis))
            throw new ArgumentException($"{Name}: a dimensão das classes deve ser um inteiro.");

        if (UsesLogits && _node.Operation is NetworkOperation.Sigmoid or NetworkOperation.Softmax)
            throw new ArgumentException($"{Name}: esta função de erro recebe valores antes da ativação. Selecione como saída o nó anterior à sigmoid ou ao Softmax.");

        if (IsMulticlass && _shape is { } shape)
        {
            var dimension = axis < 0 ? axis + shape.Count : axis;

            if (dimension < 0 || dimension >= shape.Count || shape[dimension] < 2)
                throw new ArgumentException($"{Name}: escolha uma dimensão com pelo menos duas classes.");

            if (ToPredictionTask().Kind == PredictionKind.Classification && shape[dimension] != ExpectedCount)
                throw new ArgumentException($"{Name}: a avaliação espera uma classificação por amostra. Use um vetor ou uma matriz com uma única linha ou coluna de classes.");
        }

        return new LossOptions(SelectedLoss.Kind, delta, axis);
    }

    public int? ExpectedCount { get; private set; }
    public string SelectionSummary => ExpectedCount is { } count
        ? $"Seleção: {ElementCount} elementos · tensor: {count} elementos."
        : $"Seleção: {ElementCount} elementos · formato ainda não validado.";
    public int ElementCount => Fields.Where(selection => selection.IsSelected).Sum(selection => selection.Settings.ElementCount);

    public TensorDataBindingViewModel(NetworkNode node, bool isTarget, IReadOnlyList<FieldSettingsViewModel> fields)
    {
        NodeId = node.Id;
        IsTarget = isTarget;

        foreach (var field in fields)
            Fields.Add(new FieldSelectionViewModel(field));

        Update(node, null);
    }

    public void Update(NetworkNode node, IReadOnlyList<int>? shape)
    {
        _node = node;
        _shape = shape;
        Name = (IsTarget ? "Alvo: " : "Entrada: ") + node.Name;
        var dimensions = shape ?? (node.Kind == NetworkNodeKind.Input ? node.Shape : null);
        ExpectedCount = dimensions?.Aggregate(1, (count, dimension) => count * dimension);
        ShapeText = dimensions is null ? "Formato a validar na construção da rede."
            : dimensions.Count == 0 ? "Escalar · 1 elemento" : string.Join(" × ", dimensions) + " · ordem por linhas";
        OnPropertyChanged(nameof(Name));
        OnPropertyChanged(nameof(ShapeText));
    }

    [RelayCommand]
    private void MoveUp(FieldSelectionViewModel field)
    {
        var index = Fields.IndexOf(field);

        if (index > 0)
            Fields.Move(index, index - 1);
    }

    [RelayCommand]
    private void MoveDown(FieldSelectionViewModel field)
    {
        var index = Fields.IndexOf(field);

        if (index >= 0 && index + 1 < Fields.Count)
            Fields.Move(index, index + 1);
    }

    public TensorMapping ToMapping() => new(NodeId,
        Fields.Where(field => field.IsSelected).Select(field => field.Settings.Field.Key).ToArray());

    public PredictionTask ToPredictionTask()
    {
        var selected = Fields.Where(item => item.IsSelected).ToArray();
        var categorical = selected.Length == 1 && selected[0].Settings.IsCategorical;
        var kind = Prediction == "Classificação" || Prediction == "Automático" && categorical
            ? PredictionKind.Classification : PredictionKind.Regression;

        return new PredictionTask(NodeId, kind, Values: UsesLogits ? PredictionValues.Logits : PredictionValues.Probabilities);
    }
}
