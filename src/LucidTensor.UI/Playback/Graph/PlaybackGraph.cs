using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Graph;

public sealed record PlaybackGraph(
    IReadOnlyList<TensorViewModel> Tensors,
    IReadOnlyList<PlaybackStep> Steps,
    IReadOnlyList<GradientGoalViewModel> Goals
)
{
    public IReadOnlyList<TensorViewModel> InitialValues { get; init; } = [];
}
