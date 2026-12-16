using CommunityToolkit.Mvvm.ComponentModel;

using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Graph;
using LucidTensor.UI.Playback.Explanation;
using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.Controls;

public partial class CalculationOverlayViewModel : ObservableObject
{
    [ObservableProperty]
    public partial string StepDescription { get; private set; } = "";

    [ObservableProperty]
    public partial string CalculationCaption { get; private set; } = "";

    [ObservableProperty]
    public partial string FormulaLatex { get; private set; } = "";

    [ObservableProperty, NotifyPropertyChangedFor(nameof(HasNumeric))]
    public partial string NumericLatex { get; private set; } = "";

    [ObservableProperty, NotifyPropertyChangedFor(nameof(HasResult))]
    public partial string ResultLatex { get; private set; } = "";

    [ObservableProperty, NotifyPropertyChangedFor(nameof(HasDetail))]
    public partial string Detail { get; private set; } = "";

    [ObservableProperty, NotifyPropertyChangedFor(nameof(RuleLines)), NotifyPropertyChangedFor(nameof(HasRule))]
    public partial string RuleLatex { get; private set; } = "";

    [ObservableProperty]
    public partial string ForwardEquationLatex { get; private set; } = "";

    [ObservableProperty]
    public partial string LocalDerivativeLatex { get; private set; } = "";

    [ObservableProperty]
    public partial string LocalDerivativeDescription { get; private set; } = "";

    [ObservableProperty]
    public partial string DerivativeRole { get; private set; } = "";

    [ObservableProperty]
    public partial string ContributionLegend { get; private set; } = "";

    [ObservableProperty]
    public partial string RuleDescription { get; private set; } = "";

    [ObservableProperty]
    public partial IReadOnlyList<TensorViewModel> Operands { get; private set; } = [];

    public FormulaLines CalculationDetails { get; } = [];
    public bool HasCalculationDetails => CalculationDetails.Count > 0;

    public FormulaLines Contributions { get; } = [];
    public FormulaLines Rules { get; } = [];

    public IReadOnlyList<string> RuleLines => RuleLatex.Split(@"\qquad", StringSplitOptions.RemoveEmptyEntries);
    public bool HasDetail => Detail.Length > 0;
    public bool HasRule => RuleLatex.Length > 0;
    public bool HasResult => ResultLatex.Length > 0;
    public bool HasNumeric => NumericLatex.Length > 0;

    public OperationFrame Present(
        PlaybackStep? step,
        OperationViewModel? operation,
        int index,
        int cell,
        bool showResult = true)
    {
        StepDescription = step?.Description ?? "Entrada da rede";
        CalculationCaption = operation is null
            ? ""
            : $"Cálculo {index + 1} de {step!.Calculations.Count} · {operation.DisplayName} → {operation.Output.Name}";
        Detail = step?.ForwardOutput is null ? operation?.Detail ?? "" : "";
        RuleLatex = operation?.Name == "Seed" ? "" : step?.RuleLatex ?? "";
        ForwardEquationLatex = step?.ForwardEquationLatex ?? "";
        LocalDerivativeLatex = step?.LocalDerivativeLatex ?? "";
        LocalDerivativeDescription = step?.LocalDerivativeDescription ?? "";
        DerivativeRole = operation?.DerivativeRole ?? "";
        var expressions = operation?.DerivativeExpressions ?? [];
        Contributions.Present(expressions);
        Rules.Present(RuleLines);
        CalculationDetails.Present(operation?.Presentation.CalculationDetails(operation, cell) ?? []);
        OnPropertyChanged(nameof(HasCalculationDetails));

        ContributionLegend = step?.ContributionLegend ?? "";
        RuleDescription = step?.ForwardOutput is { } output
            ? $"O gradiente recebido para {output.Name} é usado para calcular as contribuições das entradas. Se uma entrada participa de outros caminhos, suas contribuições são somadas."
            : "";
        Operands = operation?.Inputs.Distinct().ToArray() ?? [];

        var frame = operation is null ? new OperationFrame("", "", []) : operation.DescribeCell(cell);
        FormulaLatex = frame.FormulaLatex.Length > 0 ? frame.FormulaLatex : MathNotation.Text(frame.Expression);
        NumericLatex = operation?.Name == "Seed"
            ? ""
            : frame.SubstitutionLatex.Length > 0 ? frame.SubstitutionLatex : MathNotation.Text(frame.Substitution);
        ResultLatex = operation is null || !showResult
            ? ""
            : operation.CanAnimateCells
                ? $"{MathNotation.Address(operation.Output, cell)} = {MathNotation.Number(operation.Output.Snapshot.Data[cell])}"
                : $"{operation.Output.MathSymbol} = {MathNotation.Value(operation.Output.Snapshot)}";

        return frame;
    }
}
