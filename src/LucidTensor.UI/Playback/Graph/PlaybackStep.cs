using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Graph;

// A backward step owns all calculations used to differentiate one forward operation.
public sealed record PlaybackStep(
    PlaybackPhase Phase,
    IReadOnlyList<OperationViewModel> Calculations,
    string Description,
    TensorViewModel? ForwardOutput = null,
    string RuleLatex = "",
    string ForwardEquationLatex = "",
    string LocalDerivativeLatex = "",
    string LocalDerivativeDescription = "",
    string ContributionLegend = ""
);
