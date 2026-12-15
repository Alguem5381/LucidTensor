using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

using LucidTensor.UI.Models;
using LucidTensor.UI.Construction;

namespace LucidTensor.UI.ViewModels;

public partial class MainViewModel : ObservableObject
{
    public NetworkWorkspace Workspace { get; }
    public TrainingViewModel Training { get; }
    public TrainingPlaybackViewModel Playback { get; }
    public NetworkConstructionViewModel Construction { get; }

    [ObservableProperty]
    public partial bool IsNavigationOpen { get; set; }

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsTrainingPage), nameof(IsPlaybackPage), nameof(IsConstructionPage))]
    public partial ObservableObject CurrentPage { get; private set; }

    public bool IsTrainingPage => ReferenceEquals(CurrentPage, Training);
    public bool IsPlaybackPage => ReferenceEquals(CurrentPage, Playback);
    public bool IsConstructionPage => ReferenceEquals(CurrentPage, Construction);

    public MainViewModel() : this(new NetworkWorkspace())
    {
    }

    public MainViewModel(NetworkWorkspace workspace)
    {
        Workspace = workspace;
        Training = new TrainingViewModel(workspace);
        Playback = new TrainingPlaybackViewModel(workspace);
        Construction = new NetworkConstructionViewModel(workspace);
        Construction.Data.ExampleOpened += (_, epochs) => Training.Epochs = epochs.ToString(CultureInfo.InvariantCulture);
        CurrentPage = Training;
    }

    partial void OnCurrentPageChanging(ObservableObject value)
    {
        Playback.Pause();
        Workspace.IsPlaybackActive = ReferenceEquals(value, Playback);
    }

    [RelayCommand]
    private void Navigate(ObservableObject page)
    {
        CurrentPage = page;
        IsNavigationOpen = false;
    }
}
