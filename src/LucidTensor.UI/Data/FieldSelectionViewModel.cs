using CommunityToolkit.Mvvm.ComponentModel;

namespace LucidTensor.UI.Data;

public partial class FieldSelectionViewModel(FieldSettingsViewModel settings) : ObservableObject
{
    public FieldSettingsViewModel Settings { get; } = settings;
    public string Name => Settings.Name;

    [ObservableProperty]
    public partial bool IsAvailable { get; set; } = true;

    [ObservableProperty]
    public partial bool IsSelected { get; set; }
}
