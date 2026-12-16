using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.Playback.Graph;

// Reuse results inside one derivation and create a single local readout for each external operand.
internal sealed class BackwardGroupBuilder(Func<TensorSnapshot, string?, TensorViewModel> addReadout)
{
    private readonly List<OperationViewModel> _calculations = [];
    private readonly HashSet<TensorViewModel> _results = [];
    private readonly Dictionary<TensorViewModel, TensorViewModel> _inputs = [];

    public IReadOnlyList<OperationViewModel> Calculations => _calculations.AsReadOnly();

    public OperationViewModel Add(
        TensorViewModel output,
        IReadOnlyList<TensorViewModel> inputs,
        OperationPresentation presentation,
        string detail = "")
    {
        var operation = new OperationViewModel(output, inputs.Select(LocalInput).ToArray(), presentation,
            PlaybackPhase.Backward, detail);
        _calculations.Add(operation);
        _results.Add(output);

        return operation;
    }

    public void NameIncomingGradient(TensorViewModel incoming, string symbol)
    {
        if (_inputs.TryGetValue(incoming, out var readout))
            readout.MathSymbol = symbol;
    }

    private TensorViewModel LocalInput(TensorViewModel input)
    {
        if (_results.Contains(input))
            return input;

        if (_inputs.TryGetValue(input, out var existing))
            return existing;

        var readout = addReadout(input.Snapshot, input.Name);
        readout.Source = input;
        readout.Context = input.Context;
        readout.MathSymbol = input.MathSymbol;
        readout.IsGradient = input.IsGradient;
        readout.IsBackwardOnly = true;
        _inputs.Add(input, readout);

        return readout;
    }
}
