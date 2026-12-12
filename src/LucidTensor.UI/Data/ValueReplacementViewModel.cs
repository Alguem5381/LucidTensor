using CommunityToolkit.Mvvm.ComponentModel;

namespace LucidTensor.UI.Data;

public partial class ValueReplacementViewModel(string original) : ObservableObject
{
    public string Original { get; } = original;
    public string DisplayValue => Original.Length == 0 ? "(ausente)" : Original;

    [ObservableProperty]
    public partial bool Enabled { get; set; }

    [ObservableProperty]
    public partial string Replacement { get; set; } = "";
}
