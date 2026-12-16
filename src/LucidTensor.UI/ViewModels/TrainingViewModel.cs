using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

using LucidTensor.IO.Datasets;
using LucidTensor.UI.Models;
using LucidTensor.UI.Training;
using LucidTensor.UI.Validators;

namespace LucidTensor.UI.ViewModels;

public sealed record EvaluationOutput(Guid Id, string Name, PredictionTask Task);
public sealed record MetricChoice(string Name, bool IsPercentage, Func<OutputMetrics, double?> Value);
public sealed record ConfusionData(IReadOnlyList<string> Labels, int[,] Counts);

public partial class TrainingViewModel : ViewModelBase
{
    private CancellationTokenSource? _trainingCancellation;
    public NetworkWorkspace Workspace { get; }

    [ObservableProperty, NotifyDataErrorInfo, PositiveInteger]
    public partial string Epochs { get; set; } = "1";

    [ObservableProperty, NotifyDataErrorInfo, FiniteNumber(Positive = true)]
    public partial string LearningRate { get; set; } = "0.001";

    [ObservableProperty]
    public partial double Speed { get; set; } = 50;

    [ObservableProperty]
    public partial string ErrorMessage { get; set; } = "";

    [ObservableProperty]
    public partial bool CaptureSnapshots { get; set; }

    [ObservableProperty]
    public partial string TrainingStatus { get; set; } = "Configure os dados na construção da rede.";

    [ObservableProperty]
    public partial EvaluationOutput? SelectedOutput { get; set; }

    [ObservableProperty]
    public partial MetricChoice? SelectedMetric { get; set; }

    [ObservableProperty]
    public partial string SelectedSet { get; set; } = "Validação";

    [ObservableProperty]
    public partial int SelectedTab { get; set; }

    [ObservableProperty]
    public partial bool FollowTraining { get; set; } = true;

    public IReadOnlyList<string> EvaluationSets { get; } = ["Treino", "Validação", "Teste"];
    public IReadOnlyList<EvaluationOutput> Outputs { get; private set; } = [];
    public IReadOnlyList<MetricChoice> Metrics { get; private set; } = [];
    public bool IsTraining => Workspace.IsTraining;
    public bool IsBusy => IsTraining || Workspace.IsEvaluating;
    public bool CanStart => !IsBusy && Workspace.CanTrain && !Workspace.IsPlaybackActive;
    public bool CanEvaluateTest => CanStart && Workspace.Dataset?.Test.Count > 0 && Workspace.Session.History.Count > 0;
    public int CurrentEpoch => Workspace.CurrentEpoch;
    public float? MeanLoss => Workspace.MeanLoss;
    public string LossText => Format(Workspace.LatestEvaluation?.Training.Loss);
    public string ModelSummary => $"{Workspace.Network.Nodes.Count} nós · {Workspace.Network.Inputs.Count} entradas · {Workspace.Network.Outputs.Count} saídas";
    public string DataCompatibilityMessage => Workspace.DataCompatibilityMessage;
    public string ChartTitle => $"{(SelectedMetric?.Name == "Erro" ? SelectedLossName : SelectedMetric?.Name ?? "Erro")} por época";
    public string SelectedLossName => SelectedOutput is { } output && Workspace.Session.OutputLosses.TryGetValue(output.Id, out var loss)
        ? TrainingChoices.Losses.First(choice => choice.Kind == loss.Kind).Name
        : "Erro";
    public string ChartHint => "Treino e validação avaliados com os mesmos pesos ao final de cada época.";
    public string DatasetName => Workspace.Dataset?.Name ?? "Sem dados aplicados";
    public string EpochCaption => $"Época {CurrentEpoch} · {Workspace.Session.History.Count:N0} passos";
    public string TrainingValue => MetricText(Workspace.LatestEvaluation?.Training);
    public string ValidationValue => MetricText(Workspace.LatestEvaluation?.Validation);
    public string TestValue => MetricText(Workspace.TestEvaluation);
    public string TestCaption => Workspace.TestEvaluation is null ? "Avaliação separada" : "Avaliado com os pesos atuais";
    public bool HasEpochs => Workspace.Evaluations.Count > 0;
    public bool HasSelectedReport => SelectedReport is not null;
    public bool IsClassification => SelectedOutput?.Task.Kind == PredictionKind.Classification;
    public bool ShowConfusion => IsClassification && HasSelectedReport;
    public bool ShowPredictions => !IsClassification && HasSelectedReport;
    public string ResultsTitle => IsClassification ? "Categorias esperadas e previstas" : "Valores esperados e previstos";
    public string ResultsHint => IsClassification
        ? "Linhas: categoria esperada. Colunas: categoria prevista. A maior saída define a classe; " +
          (SelectedOutput?.Task.Values == PredictionValues.Logits
              ? "para saída binária em logits, usamos o limiar 0."
              : "para saída binária em probabilidades, usamos o limiar 0,5.")
        : "Cada ponto compara um valor esperado com sua previsão. A linha diagonal representa uma previsão exata; exibimos até 2.000 valores.";
    public string ResultsEmptyMessage => SelectedSet == "Teste"
        ? "Use ‘Avaliar teste’ após o treinamento para consultar o conjunto reservado."
        : "Os resultados aparecem após uma época completa. Confira se este conjunto possui amostras.";
    public string ResultSummary => SelectedReport is { } report && CurrentMetrics is { } metric
        ? $"{report.Count} amostras · erro {Format(metric.Loss)}" +
          (metric.Accuracy is { } accuracy ? $" · acurácia {accuracy:P1}"
              : $" · MAE {Format(metric.MeanAbsoluteError)} · RMSE {Format(metric.RootMeanSquaredError)}") : "";
    public ConfusionData? Confusion => CurrentMetrics?.Confusion is { } matrix && SelectedOutput?.Task.ClassLabels is { } labels
        ? new ConfusionData(labels, matrix) : null;
    public IReadOnlyList<PredictionPoint> Predictions => CurrentMetrics?.Predictions ?? [];
    private EvaluationReport? SelectedReport => SelectedSet switch
    {
        "Treino" => Workspace.LatestEvaluation?.Training,
        "Teste" => Workspace.TestEvaluation,
        _ => Workspace.LatestEvaluation?.Validation
    };
    private OutputMetrics? CurrentMetrics => SelectedOutput is { } output ? SelectedReport?.Outputs.GetValueOrDefault(output.Id) : null;
    public event EventHandler? PlotChanged;

    public TrainingViewModel(NetworkWorkspace workspace)
    {
        Workspace = workspace;
        LearningRate = workspace.LearningRate.ToString(CultureInfo.InvariantCulture);
        Workspace.PropertyChanged += OnWorkspaceChanged;
        SetOutputs();
        TrainingStatus = workspace.LatestEvaluation is { } evaluation ? $"Época {evaluation.Epoch} concluída."
            : workspace.HasExamples ? "Pronto para treinar." : "Configure os dados na construção da rede.";
    }

    partial void OnLearningRateChanged(string value)
    {
        if (FiniteNumberAttribute.TryParse(value, out var rate) && rate > 0 && !IsBusy)
            Workspace.LearningRate = rate;
    }

    partial void OnSelectedOutputChanged(EvaluationOutput? value)
    {
        var previousMetric = SelectedMetric?.Name;
        Metrics = value?.Task.Kind == PredictionKind.Classification
            ? [new("Erro", false, metrics => metrics.Loss), new("Acurácia", true, metrics => metrics.Accuracy)]
            : [new("Erro", false, metrics => metrics.Loss), new("Erro absoluto médio", false, metrics => metrics.MeanAbsoluteError),
                new("Raiz do erro quadrático médio", false, metrics => metrics.RootMeanSquaredError)];
        OnPropertyChanged(nameof(Metrics));
        SelectedMetric = Metrics.FirstOrDefault(metric => metric.Name == previousMetric) ?? Metrics[0];
        PublishResults();
    }
    partial void OnSelectedMetricChanged(MetricChoice? value) => PublishResults();
    partial void OnSelectedSetChanged(string value) => PublishResults();
    partial void OnSelectedTabChanged(int value) => PlotChanged?.Invoke(this, EventArgs.Empty);
    partial void OnFollowTrainingChanged(bool value) => PlotChanged?.Invoke(this, EventArgs.Empty);

    private void SetOutputs()
    {
        var selectedId = SelectedOutput?.Id;
        Outputs = Workspace.Network.Outputs.Select(node => new EvaluationOutput(
            node.Id,
            node.Name,
            Workspace.Dataset?.Tasks.FirstOrDefault(task => task.OutputId == node.Id) ?? new PredictionTask(node.Id, PredictionKind.Regression))).ToArray();
        OnPropertyChanged(nameof(Outputs));
        SelectedOutput = Outputs.FirstOrDefault(output => output.Id == selectedId) ?? Outputs.FirstOrDefault();
    }

    private void OnWorkspaceChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName == nameof(NetworkWorkspace.IsPlaybackActive) && Workspace.IsPlaybackActive)
            _trainingCancellation?.Cancel();

        if (args.PropertyName == nameof(NetworkWorkspace.Session))
        {
            SetOutputs();
            OnPropertyChanged(nameof(ChartTitle));
            OnPropertyChanged(nameof(SelectedLossName));
            ErrorMessage = "";
            TrainingStatus = "Pronto para treinar.";
            SelectedSet = Workspace.Dataset?.Validation.Count > 0 ? "Validação" : "Treino";
        }

        if (args.PropertyName == nameof(NetworkWorkspace.LearningRate))
            LearningRate = Workspace.LearningRate.ToString(CultureInfo.InvariantCulture);

        foreach (var property in new[] { nameof(IsTraining), nameof(IsBusy), nameof(CanStart), nameof(CanEvaluateTest),
                     nameof(CurrentEpoch), nameof(EpochCaption), nameof(ModelSummary), nameof(DatasetName), nameof(DataCompatibilityMessage) })
            OnPropertyChanged(property);

        TrainCommand.NotifyCanExecuteChanged();
        EvaluateTestCommand.NotifyCanExecuteChanged();

        if (args.PropertyName is nameof(NetworkWorkspace.Evaluations) or nameof(NetworkWorkspace.LatestEvaluation)
            or nameof(NetworkWorkspace.TestEvaluation) or nameof(NetworkWorkspace.IsTraining))
            PublishResults();
    }

    private void PublishResults()
    {
        foreach (var property in new[] { nameof(ChartTitle), nameof(SelectedLossName), nameof(LossText), nameof(TrainingValue), nameof(ValidationValue),
                     nameof(TestValue), nameof(TestCaption), nameof(HasEpochs), nameof(HasSelectedReport), nameof(IsClassification),
                     nameof(ShowConfusion), nameof(ShowPredictions), nameof(ResultsTitle), nameof(ResultsHint), nameof(ResultsEmptyMessage),
                     nameof(ResultSummary), nameof(Confusion), nameof(Predictions) })
            OnPropertyChanged(property);

        PlotChanged?.Invoke(this, EventArgs.Empty);
    }

    public IReadOnlyList<CurvePoint> GetCurve(bool validation)
    {
        if (SelectedOutput is not { } output || SelectedMetric is not { } metric)
            return [];

        var points = new List<CurvePoint>();

        foreach (var epoch in Workspace.Evaluations)
        {
            var report = validation ? epoch.Validation : epoch.Training;

            if (report?.Outputs.TryGetValue(output.Id, out var metrics) == true && metric.Value(metrics) is { } value)
                points.Add(new CurvePoint(epoch.Epoch, value));
        }

        return ChartSampling.Reduce(points);
    }

    private string MetricText(EvaluationReport? report)
    {
        var value = SelectedOutput is { } output && report?.Outputs.TryGetValue(output.Id, out var metrics) == true
            ? SelectedMetric?.Value(metrics) : null;

        return value is { } number && SelectedMetric?.IsPercentage == true ? number.ToString("P1") : Format(value);
    }
    private static string Format(double? value) => value?.ToString("G5", CultureInfo.CurrentCulture) ?? "—";

    [RelayCommand(CanExecute = nameof(CanEvaluateTest), IncludeCancelCommand = true)]
    private async Task EvaluateTestAsync(CancellationToken cancellationToken)
    {
        ErrorMessage = "";
        TrainingStatus = "Avaliando o conjunto de teste…";

        try
        {
            await Workspace.EvaluateTestAsync(cancellationToken);
            SelectedSet = "Teste";
            SelectedTab = 1;
            TrainingStatus = "Teste avaliado. Os parâmetros foram preservados.";
        }
        catch (OperationCanceledException)
        {
            TrainingStatus = "Avaliação interrompida.";
        }
        catch (InvalidOperationException exception)
        {
            Debug.WriteLine(exception);
            ErrorMessage = "Não foi possível avaliar: a rede produziu valores inválidos.";
            TrainingStatus = "Avaliação interrompida.";
        }
    }

    [RelayCommand(CanExecute = nameof(CanStart), IncludeCancelCommand = true)]
    private async Task TrainAsync(CancellationToken cancellationToken)
    {
        ValidateAllProperties();

        if (HasErrors)
        {
            ErrorMessage = "Épocas e taxa de aprendizagem devem ser maiores que zero.";

            return;
        }

        var epochs = int.Parse(Epochs);
        FiniteNumberAttribute.TryParse(LearningRate, out var learningRate);
        var examples = Workspace.GetTrainingExamples();
        Workspace.LearningRate = learningRate;
        ErrorMessage = "";
        Workspace.IsTraining = true;
        TrainingStatus = "Treinando…";
        using var trainingCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        _trainingCancellation = trainingCancellation;

        try
        {
            for (var epoch = 0; epoch < epochs; epoch++)
            {
                trainingCancellation.Token.ThrowIfCancellationRequested();
                await Workspace.TrainEpochAsync(examples, CaptureSnapshots, trainingCancellation.Token);
                var delay = (int)((100 - Math.Clamp(Speed, 0, 100)) * 5);

                if (delay > 0)
                    await Task.Delay(delay, trainingCancellation.Token);
            }

            TrainingStatus = "Treinamento concluído.";
        }
        catch (OperationCanceledException) when (trainingCancellation.IsCancellationRequested)
        {
            TrainingStatus = Workspace.IsPlaybackActive ? "Treinamento pausado para acompanhar as operações." : "Treinamento interrompido.";
        }
        catch (InvalidOperationException exception)
        {
            Debug.WriteLine(exception);
            ErrorMessage = "A rede produziu valores inválidos. Confira a taxa de aprendizagem e a escala dos dados.";
            TrainingStatus = "Treinamento interrompido.";
        }
        finally
        {
            _trainingCancellation = null;
            Workspace.IsTraining = false;
        }
    }
}
