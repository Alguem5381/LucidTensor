using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Operations;

internal sealed class AdaptiveUpdatePresentation(string name, string displayName, bool adam)
    : OperationPresentation(name, displayName, "Parâmetro atualizado", adam ? "Adam" : "SGD+m")
{
    public override bool CanAnimate(OperationViewModel operation) => operation.OptimizerDetails is not null;

    public override OperationFrame Describe(OperationViewModel operation, int cell)
    {
        if (operation.OptimizerDetails is not { } details)
            return base.Describe(operation, cell);

        var parameter = operation.Inputs[0];
        var gradient = operation.Inputs[1];
        var direction = details.Values[adam ? "Direction" : "Velocity"][cell];
        var update = adam
            ? $@"\frac{{\hat{{m}}_t}}{{\sqrt{{\hat{{v}}_t}}+{MathNotation.Number(details.Settings["Epsilon"])}}}"
            : "v_t";

        return new OperationFrame("", "", [new CellFocus(parameter.Id, cell), new CellFocus(gradient.Id, cell)],
            $@"{MathNotation.Address(operation.Output, cell)}={MathNotation.Address(parameter, cell)}-\eta\,{update}",
            $@"({MathNotation.Number(parameter.Snapshot.Data[cell])})-({MathNotation.Number(operation.LearningRate)})\times({MathNotation.Number(direction)})");
    }

    public override IReadOnlyList<string> CalculationDetails(OperationViewModel operation, int cell)
    {
        if (operation.OptimizerDetails is not { } details)
            return [];

        string Value(string key) => MathNotation.Number(details.Values[key][cell]);
        string Setting(string key) => MathNotation.Number(details.Settings[key]);
        var gradient = MathNotation.Number(operation.Inputs[1].Snapshot.Data[cell]);

        if (!adam)
            return
            [
                $@"t={details.Step},\quad g_t={gradient}",
                $@"\mu = {Setting("Momentum")},\quad v_{{t-1}}={Value("PreviousVelocity")}",
                $@"v_t=\mu v_{{t-1}}+g_t={Value("Velocity")}"
            ];

        return
        [
            $@"t={details.Step},\quad g_t={gradient}",
            $@"\beta_1={Setting("Beta1")},\quad \beta_2={Setting("Beta2")}",
            $@"m_{{t-1}}={Value("PreviousFirstMoment")},\quad v_{{t-1}}={Value("PreviousSecondMoment")}",
            $@"m_t=\beta_1 m_{{t-1}}+(1-\beta_1)g_t={Value("FirstMoment")}",
            $@"v_t=\beta_2 v_{{t-1}}+(1-\beta_2)g_t^2={Value("SecondMoment")}",
            $@"\hat{{m}}_t=\frac{{m_t}}{{1-\beta_1^t}}={Value("CorrectedFirstMoment")}",
            $@"\hat{{v}}_t=\frac{{v_t}}{{1-\beta_2^t}}={Value("CorrectedSecondMoment")}"
        ];
    }
}
