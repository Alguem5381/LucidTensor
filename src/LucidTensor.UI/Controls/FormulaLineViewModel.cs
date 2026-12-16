using CommunityToolkit.Mvvm.ComponentModel;

namespace LucidTensor.UI.Controls;

public partial class FormulaLineViewModel : ObservableObject
{
    [ObservableProperty]
    public partial string Latex { get; set; } = "";
}
