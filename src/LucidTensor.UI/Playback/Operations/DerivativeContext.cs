using LucidTensor.Core;
using LucidTensor.Core.Diagnostics;
using LucidTensor.UI.Playback.Explanation;

namespace LucidTensor.UI.Playback.Operations;

// Symbols and shape information shared by the explanation of one captured forward operation.
public sealed class DerivativeContext(BackwardStepSnapshot step, Func<TensorSnapshot, string> symbol)
{
    private readonly IReadOnlyList<TensorSnapshot> _inputs = step.Output.Creator!.Inputs;

    public OperationOptions Options => step.Output.Creator!.Options;
    public int Elements => _inputs[0].Data.Count;
    public int Groups => Options.Axis >= 0 && Options.Axis < _inputs[0].Shape.Count
        ? Elements / _inputs[0].Shape[Options.Axis] : 1;

    public string A => symbol(_inputs[0]);
    public string B => _inputs.Count > 1 ? symbol(_inputs[1]) : "";
    public string Output => symbol(step.Output);
    public string Incoming => MathNotation.Gradient(Output);
    public string GradientA => MathNotation.Gradient(A);
    public string GradientB => MathNotation.Gradient(B);
    public string PartialA => $@"\frac{{\partial {Output}}}{{\partial {A}}}";
    public string PartialB => $@"\frac{{\partial {Output}}}{{\partial {B}}}";
    public string DeltaA => $@"\mathrm{{d}}{A}";
    public string DeltaB => $@"\mathrm{{d}}{B}";
    public bool Repeated => _inputs.Count == 2 && _inputs[0] == _inputs[1];
    public bool ScalarOperands => _inputs.All(input => input.Shape.Count == 0);

    public string Differential(string expression) => $@"\mathrm{{d}}{Output}={expression}";

    public string Reduce(int input, string expression)
        => _inputs[input].Shape.Count == 0 && step.Output.Shape.Count > 0
            ? $@"\operatorname{{sum}}\left({expression}\right)"
            : expression;
}
