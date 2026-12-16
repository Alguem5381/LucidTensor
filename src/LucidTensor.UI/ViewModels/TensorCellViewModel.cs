using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;

namespace LucidTensor.UI.ViewModels;

public partial class TensorCellViewModel(int index, int columns, float value, int displayRow, int displayColumn)
    : ObservableObject
{
    public int Index { get; } = index;
    public string Coordinates { get; } = $"{index / columns + 1},{index % columns + 1}";
    public string Text { get; } = value.ToString("G4", CultureInfo.InvariantCulture);
    public double X { get; } = displayColumn * 68;
    public double Y { get; } = displayRow * 48;

    [ObservableProperty]
    public partial double ValueOpacity { get; set; } = 1;

    [ObservableProperty]
    public partial bool IsHighlighted { get; set; }
}
