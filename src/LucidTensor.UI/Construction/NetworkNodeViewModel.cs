using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;

using LucidTensor.Core;

namespace LucidTensor.UI.Construction;

public partial class NetworkNodeViewModel(NetworkNode definition) : ObservableObject
{
    public NetworkNode Definition { get; private set; } = definition;
    public Guid Id => Definition.Id;
    public string Name => Definition.Name;
    public bool IsInput => Definition.Kind == NetworkNodeKind.Input;
    public bool IsOperation => Definition.Kind == NetworkNodeKind.Operation;
    public bool IsValue => Definition.Kind is NetworkNodeKind.Constant or NetworkNodeKind.Parameter;
    public string KindText => Definition.Operation is { } operation ? NetworkTools.Find(operation).Name
        : NetworkTools.Roles.First(role => role.Kind == Definition.Kind).Name;
    public string Preview => IsValue
        ? string.Join("  ", Definition.Data.Take(6).Select(value => value.ToString("G4", CultureInfo.InvariantCulture))) +
          (Definition.Data.Count > 6 ? " …" : "")
        : IsInput ? "Recebe os dados de entrada" : $"{Definition.Inputs.Count} entrada(s)";
    public double Width => 216;
    public double Height => 132;

    [ObservableProperty]
    public partial double X { get; set; }

    [ObservableProperty]
    public partial double Y { get; set; }

    [ObservableProperty]
    public partial bool IsSelected { get; set; }

    [ObservableProperty]
    public partial bool IsOutput { get; set; }

    [ObservableProperty]
    public partial string ShapeText { get; private set; } = "A validar";

    public void Refresh(NetworkNode node, IReadOnlyList<int>? shape, bool isOutput)
    {
        Definition = node;
        IsOutput = isOutput;
        var dimensions = shape ?? (IsOperation ? null : node.Shape);
        ShapeText = dimensions is null ? "Formato a validar"
            : dimensions.Count == 0 ? "Escalar" : string.Join(" × ", dimensions);

        foreach (var property in new[] { nameof(Name), nameof(KindText), nameof(Preview), nameof(IsValue), nameof(IsOperation), nameof(IsInput) })
            OnPropertyChanged(property);
    }
}
