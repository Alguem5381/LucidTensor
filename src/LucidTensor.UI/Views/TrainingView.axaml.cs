using Avalonia.Controls;
using Avalonia.Threading;

using LucidTensor.UI.Training;
using LucidTensor.UI.ViewModels;

using ScottPlot;

namespace LucidTensor.UI.Views;

public partial class TrainingView : UserControl
{
    private TrainingViewModel? _model;
    private readonly DispatcherTimer _redrawTimer = new(DispatcherPriority.Input, Dispatcher.UIThread) { Interval = TimeSpan.FromMilliseconds(125) };
    private readonly List<Coordinates> _training = [];
    private readonly List<Coordinates> _validation = [];
    private readonly List<Coordinates> _predictions = [];
    private readonly List<Coordinates> _diagonal = [];
    private bool _needsRedraw;
    private bool _fitRequested = true;
    private string? _curveIdentity;
    private IReadOnlyList<PredictionPoint>? _lastPredictions;
    private readonly ScottPlot.Plottables.Scatter _trainingSeries;
    private readonly ScottPlot.Plottables.Scatter _validationSeries;

    public TrainingView()
    {
        InitializeComponent();
        GraficoPlot.UserInputProcessor.DoubleLeftClickBenchmark(false);
        PredictionsPlot.UserInputProcessor.DoubleLeftClickBenchmark(false);

        _trainingSeries = AddSeries(GraficoPlot.Plot, _training, "Treino", "#168CA7", true);
        _validationSeries = AddSeries(GraficoPlot.Plot, _validation, "Validação", "#B56B25", true);
        GraficoPlot.Plot.XLabel("Época");
        GraficoPlot.Plot.ShowLegend();
        AddSeries(PredictionsPlot.Plot, _predictions, "Previsões", "#168CA7", false);
        AddSeries(PredictionsPlot.Plot, _diagonal, "Previsão exata", "#90A9B0", true);
        PredictionsPlot.Plot.XLabel("Valor esperado");
        PredictionsPlot.Plot.YLabel("Valor previsto");
        PredictionsPlot.Plot.ShowLegend();

        DataContextChanged += (_, _) => ObserveModel(DataContext as TrainingViewModel);
        AttachedToVisualTree += (_, _) =>
        {
            ObserveModel(DataContext as TrainingViewModel);
            _redrawTimer.Start();
        };
        DetachedFromVisualTree += (_, _) =>
        {
            _redrawTimer.Stop();
            ObserveModel(null);
        };
        _redrawTimer.Tick += (_, _) => RefreshPlots();
        SizeChanged += (_, _) => AdaptToWidth();
    }

    private void AdaptToWidth()
    {
        var compact = Bounds.Width < 640;
        Grid.SetRow(TrainingActions, compact ? 1 : 0);
        Grid.SetColumn(TrainingActions, compact ? 0 : 1);
        Grid.SetColumnSpan(TrainingActions, compact ? 2 : 1);

        MetricSelectors.ColumnDefinitions = new ColumnDefinitions(compact ? "Auto,*" : "Auto,*,Auto,*");
        MetricSelectors.RowSpacing = compact ? 6 : 0;
        Grid.SetRow(MetricLabel, compact ? 1 : 0);
        Grid.SetColumn(MetricLabel, compact ? 0 : 2);
        Grid.SetRow(MetricSelector, compact ? 1 : 0);
        Grid.SetColumn(MetricSelector, compact ? 1 : 3);
        EvaluationOutputSelector.MinWidth = compact ? 0 : 150;
        EvaluationOutputSelector.HorizontalAlignment = compact
            ? Avalonia.Layout.HorizontalAlignment.Stretch : Avalonia.Layout.HorizontalAlignment.Left;
    }

    private static ScottPlot.Plottables.Scatter AddSeries(Plot plot, List<Coordinates> coordinates, string name, string color, bool lines)
    {
        var series = plot.Add.Scatter(new ScottPlot.DataSources.ScatterSourceCoordinatesList(coordinates));
        series.LegendText = name;
        series.Color = ScottPlot.Color.FromHex(color);
        series.LineWidth = lines ? 2 : 0;
        series.MarkerSize = lines ? 0 : 5;

        return series;
    }

    private void ObserveModel(TrainingViewModel? model)
    {
        if (ReferenceEquals(_model, model))
            return;

        if (_model is not null)
            _model.PlotChanged -= RequestRedraw;

        _model = model;

        if (_model is not null)
            _model.PlotChanged += RequestRedraw;

        _fitRequested = true;
        RequestRedraw(this, EventArgs.Empty);
    }

    private void RequestRedraw(object? sender, EventArgs args) => _needsRedraw = true;

    private void RefreshPlots()
    {
        if (!_needsRedraw || _model is null)
            return;

        _needsRedraw = false;

        if (_model.SelectedTab == 0)
            RefreshCurves();
        else
            RefreshPredictions();
    }

    private void RefreshCurves()
    {
        var identity = $"{_model!.Workspace.Session.GetHashCode()}:{_model.SelectedOutput?.Id}:{_model.SelectedMetric?.Name}";
        _fitRequested |= identity != _curveIdentity;
        _curveIdentity = identity;
        _training.Clear();
        _validation.Clear();
        _training.AddRange(_model.GetCurve(false).Select(point => new Coordinates(point.X, point.Y)));
        _validation.AddRange(_model.GetCurve(true).Select(point => new Coordinates(point.X, point.Y)));
        _trainingSeries.MarkerSize = _training.Count == 1 ? 5 : 0;
        _validationSeries.MarkerSize = _validation.Count == 1 ? 5 : 0;
        GraficoPlot.Plot.YLabel(_model.SelectedMetric?.IsPercentage == true ? "Acurácia (0 a 1)" : _model.SelectedMetric?.Name ?? "Erro");

        if (_training.Count > 0 && (_fitRequested || _model.FollowTraining))
        {
            GraficoPlot.Plot.Axes.AutoScale();
            _fitRequested = false;
        }

        GraficoPlot.Refresh();
    }

    private void RefreshPredictions()
    {
        var predictions = _model!.Predictions;

        if (ReferenceEquals(predictions, _lastPredictions))
            return;

        _lastPredictions = predictions;
        _predictions.Clear();
        _diagonal.Clear();
        _predictions.AddRange(predictions.Select(point => new Coordinates(point.Expected, point.Predicted)));

        if (predictions.Count > 0)
        {
            var minimum = predictions.Min(point => Math.Min(point.Expected, point.Predicted));
            var maximum = predictions.Max(point => Math.Max(point.Expected, point.Predicted));
            _diagonal.Add(new Coordinates(minimum, minimum));
            _diagonal.Add(new Coordinates(maximum, maximum));
            PredictionsPlot.Plot.Axes.AutoScale();
        }

        PredictionsPlot.Refresh();
    }
}
