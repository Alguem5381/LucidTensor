using LucidTensor.Core;

using CommunityToolkit.Mvvm.ComponentModel;

using LucidTensor.UI.Playback.Graph;
using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.ViewModels;

public partial class OperationViewModel(
    TensorViewModel output,
    IReadOnlyList<TensorViewModel> inputs,
    OperationPresentation presentation,
    PlaybackPhase phase = PlaybackPhase.Forward,
    string detail = "") : ObservableObject
{
    public TensorViewModel Output { get; } = output;
    public IReadOnlyList<TensorViewModel> Inputs { get; } = inputs;
    public OperationPresentation Presentation { get; } = presentation;
    public string Name => Presentation.Name;
    public bool Repeated => Inputs.Count == 2 && Inputs[0].Snapshot == Inputs[1].Snapshot;
    public string DisplayName => Presentation.DisplayName(Repeated);
    public string Label => Presentation.Glyph(Repeated);
    public bool CanAnimateCells => Presentation.CanAnimate(this);

    public OperationFrame DescribeCell(int cell) => Presentation.Describe(this, cell);

    public PlaybackPhase Phase { get; } = phase;
    public string Detail { get; } = detail;
    public int? ContributionIndex { get; internal set; }
    public string DerivativeRole { get; internal set; } = "";
    public IReadOnlyList<string> DerivativeExpressions { get; internal set; } = [];
    public float LearningRate { get; init; }
    public OptimizerStepDetails? OptimizerDetails { get; init; }
    public bool IsVertical { get; internal set; }
    public double X { get; internal set; }
    public double Y { get; internal set; }
    public double Width => 96;
    public double Height => 72;

    [ObservableProperty]
    public partial bool IsVisible { get; set; }

    [ObservableProperty]
    public partial bool IsActive { get; set; }
}
