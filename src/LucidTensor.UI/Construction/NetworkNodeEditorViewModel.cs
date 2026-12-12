using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;

namespace LucidTensor.UI.Construction;

public partial class NetworkNodeEditorViewModel : ObservableObject
{
    [ObservableProperty]
    public partial string Name { get; set; } = "";

    [ObservableProperty]
    public partial string ShapeText { get; set; } = "";

    [ObservableProperty]
    public partial string ValuesText { get; set; } = "";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasSecondOperand))]
    public partial OperationTool Operation { get; set; } = NetworkTools.Operations[0];

    [ObservableProperty]
    public partial NetworkNodeViewModel? FirstOperand { get; set; }

    [ObservableProperty]
    public partial NetworkNodeViewModel? SecondOperand { get; set; }

    public OperationSettingsViewModel Settings { get; } = new();

    partial void OnOperationChanged(OperationTool value) => Settings.Operation = value.Operation;

    public bool HasSecondOperand => Operation.InputCount == 2;

    public void Load(NetworkNodeViewModel? selected, IReadOnlyList<NetworkNodeViewModel> nodes)
    {
        if (selected is null)
        {
            Name = ShapeText = ValuesText = "";
            FirstOperand = SecondOperand = null;

            return;
        }

        Settings.Load(selected.Definition);
        Name = selected.Name;
        ShapeText = string.Join(" ", selected.Definition.Shape);
        ValuesText = string.Join(" ", selected.Definition.Data
            .Select(value => value.ToString("R", CultureInfo.InvariantCulture)));
        FirstOperand = nodes.FirstOrDefault(node => node.Id == selected.Definition.Inputs.ElementAtOrDefault(0));
        SecondOperand = nodes.FirstOrDefault(node => node.Id == selected.Definition.Inputs.ElementAtOrDefault(1));

        if (selected.Definition.Operation is { } operation)
            Operation = NetworkTools.Find(operation);
    }
}
