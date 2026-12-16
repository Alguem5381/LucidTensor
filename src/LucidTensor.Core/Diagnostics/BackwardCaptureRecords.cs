namespace LucidTensor.Core.Diagnostics;

internal sealed record CapturedGradientContribution(int InputIndex, Tensor Input, Tensor Gradient,
    Tensor? PreviousGradient, Tensor AccumulatedGradient);

internal sealed record CapturedBackwardStep(Tensor Output, Tensor IncomingGradient,
    IReadOnlyList<Tensor> Calculations, IReadOnlyList<CapturedGradientContribution> Contributions);
