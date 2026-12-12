using System.Globalization;

using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Graph;
using LucidTensor.UI.Playback.Layout;
using LucidTensor.UI.Controls.Graphs;

namespace LucidTensor.UI.Controls;

public class GraphConnections : Control
{
    private TrainingPlaybackViewModel? _model;
    private IReadOnlyList<OperationViewModel>? _operations;
    private readonly Dictionary<OperationViewModel, Point[][]> _paths = [];
    private readonly Dictionary<TensorViewModel, Point[]> _gradientPaths = [];
    private Rect[] _obstacles = [];
    private bool _updateLayout;
    private readonly Dictionary<object, ConnectionRoutingContext> _routing = [];

    public GraphConnections()
    {
        DataContextChanged += (_, _) => ObserveModel(DataContext as TrainingPlaybackViewModel);
        AttachedToVisualTree += (_, _) => ObserveModel(DataContext as TrainingPlaybackViewModel);
        DetachedFromVisualTree += (_, _) => ObserveModel(null);
    }

    private void ObserveModel(TrainingPlaybackViewModel? model)
    {
        if (ReferenceEquals(_model, model))
            return;

        if (_model is not null)
            _model.StateChanged -= OnStateChanged;

        _model = model;

        if (_model is not null)
            _model.StateChanged += OnStateChanged;

        InvalidateVisual();
    }

    private void OnStateChanged(object? sender, EventArgs args) => InvalidateVisual();

    public override void Render(DrawingContext context)
    {
        base.Render(context);

        if (_model is null || _model.IsRepositioning)
            return;

        foreach (var group in _model.Steps.Where(step => step.ForwardOutput is not null))
        {
            if (!group.Calculations.Any(operation => operation.IsVisible))
                continue;

            var bounds = GroupBounds(group).Inflate(22);

            var selected = group == _model.ActiveStep;

            context.DrawRectangle(
                Brush.Parse(selected ? "#1454DEFD" : "#08A0B9B6"),
                new Pen(Brush.Parse(selected ? "#49C6E5" : "#CFDFDD")),
                bounds,
                8,
                8
            );

            var title = new FormattedText(
                group.Description,
                CultureInfo.CurrentCulture,
                FlowDirection.LeftToRight,
                Typeface.Default,
                11,
                Brush.Parse("#526877")
            );

            context.DrawText(title, bounds.TopLeft + new Vector(6, 3));
        }

        PrepareConnections();
        DrawIncomingGradients(context);

        foreach (var operation in _model.Operations.Where(operation => operation.IsVisible))
        {
            if (!_paths.TryGetValue(operation, out var paths))
            {
                var group = _model.Steps.First(step => step.Calculations.Contains(operation));
                var operations = _updateLayout
                    ? _model.Operations.Where(item => item.Phase != PlaybackPhase.Backward).ToArray()
                    : operation.Phase is PlaybackPhase.Forward or PlaybackPhase.Loss
                        ? _model.Operations.Where(item => item.Phase is PlaybackPhase.Forward or PlaybackPhase.Loss).ToArray()
                        : group.Calculations;
                object routingKey = _updateLayout ? PlaybackPhase.Update
                    : operation.Phase is PlaybackPhase.Forward or PlaybackPhase.Loss ? PlaybackPhase.Forward : group;

                if (!_routing.TryGetValue(routingKey, out var routing))
                {
                    routing = new ConnectionRoutingContext();
                    _routing.Add(routingKey, routing);
                }

                paths = GraphConnectionRouter.ForOperation(operation, Obstacles(operations), routing);
                _paths.Add(operation, paths);
            }

            var inFocus = _model.ActiveStep?.Calculations.Contains(operation) == true;
            var color = operation.IsActive ? "#00A78B" : inFocus ? "#728D98" : "#B6C8CC";
            var pen = new Pen(Brush.Parse(color), operation.IsActive ? 2.2 : 1.5);

            foreach (var path in paths)
                GraphConnectionDrawing.DrawPath(context, pen, path);

            if (operation.Inputs.Count > 1)
                for (var index = 0; index < operation.Inputs.Count; index++)
                {
                    if (paths[index].Length == 0)
                        continue;

                    var entry = paths[index][^1];
                    var label = operation.IsVertical ? entry + new Vector(4, -18) : entry + new Vector(-17, -16);
                    DrawText(context, (index + 1).ToString(CultureInfo.CurrentCulture), label, pen.Brush!);
                }
        }

        // Dots identify reuse of the same tensor; crossings between independent paths have no dot.
        var branches = _model.Operations.Where(operation => operation.IsVisible)
            .SelectMany(operation => operation.Inputs.Select((input, index) => (input, path: _paths[operation][index])))
            .Where(item => item.path.Length > 2).GroupBy(item => item.input).Where(group => group.Count() > 1);

        foreach (var branch in branches)
            foreach (var point in branch.Select(item => item.path[1]).Distinct())
                context.DrawEllipse(Brush.Parse("#728D98"), null, point, 3, 3);
    }

    private void PrepareConnections()
    {
        if (_model is null)
            return;

        var updating = _model.ActiveStep?.Phase == PlaybackPhase.Update;

        if (ReferenceEquals(_operations, _model.Operations) && _updateLayout == updating)
            return;

        _updateLayout = updating;
        _operations = _model.Operations;
        _paths.Clear();
        _gradientPaths.Clear();
        _routing.Clear();
        _obstacles = Obstacles(_operations.Where(operation => operation.Phase != PlaybackPhase.Update));
    }

    private static Rect[] Obstacles(IEnumerable<OperationViewModel> operations)
    {
        var array = operations.ToArray();

        return [.. array.SelectMany(operation => operation.Inputs.Append(operation.Output)).Distinct()
            .Select(tensor => new Rect(tensor.X, tensor.Y, tensor.Width, tensor.Height)),
            .. array.Select(operation => new Rect(operation.X, operation.Y, operation.Width, operation.Height))];
    }

    private void DrawIncomingGradients(DrawingContext context)
    {
        if (_model?.ActiveStep is not { Phase: PlaybackPhase.Backward, ForwardOutput: not null } active)
            return;

        var pen = new Pen(Brush.Parse("#8D61B5"), 2);
        var received = active.Calculations.SelectMany(operation => operation.Inputs).Distinct()
            .Where(input => input.IsVisible && input.Source is { IsVisible: true, IsGradient: true });

        foreach (var input in received)
        {
            var source = input.Source!;

            if (!_gradientPaths.TryGetValue(input, out var path))
            {
                path = GraphConnectionRouter.Between(source, input, _obstacles);
                _gradientPaths.Add(input, path);
            }

            GraphConnectionDrawing.DrawPath(context, pen, path);
        }
    }

    private static Rect GroupBounds(PlaybackStep step)
        => step.Calculations.SelectMany(operation => operation.Inputs.Append(operation.Output)).Distinct()
            .Select(tensor => new Rect(tensor.X, tensor.Y, tensor.Width, tensor.Height))
            .Aggregate((left, right) => left.Union(right));

    private static void DrawText(DrawingContext context, string text, Point position, IBrush brush)
        => context.DrawText(new FormattedText(text, CultureInfo.CurrentCulture,
            FlowDirection.LeftToRight, Typeface.Default, 10, brush), position);
}
