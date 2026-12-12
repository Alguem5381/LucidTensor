using System.Globalization;

using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

using LucidTensor.UI.Controls.Graphs;

namespace LucidTensor.UI.Construction;

public sealed class NetworkDraftConnections : Control
{
    private NetworkConstructionViewModel? _model;
    private readonly Dictionary<(Guid Target, int Slot), Point[]> _paths = [];
    private bool _needsRouting = true;

    public NetworkDraftConnections()
    {
        DataContextChanged += (_, _) => Observe(DataContext as NetworkConstructionViewModel);
        AttachedToVisualTree += (_, _) => Observe(DataContext as NetworkConstructionViewModel);
        DetachedFromVisualTree += (_, _) => Observe(null);
    }

    private void Observe(NetworkConstructionViewModel? model)
    {
        if (_model is not null)
            _model.SceneChanged -= OnSceneChanged;

        _model = model;

        if (_model is not null)
            _model.SceneChanged += OnSceneChanged;

        OnSceneChanged(this, EventArgs.Empty);
    }

    private void OnSceneChanged(object? sender, EventArgs args)
    {
        _needsRouting = true;
        InvalidateVisual();
    }

    public override void Render(DrawingContext context)
    {
        base.Render(context);

        if (_model is null)
            return;

        var nodes = _model.Nodes.ToDictionary(node => node.Id);

        if (_needsRouting)
        {
            _paths.Clear();
            var routing = new ConnectionRoutingContext();
            var obstacles = nodes.Values.Select(node => new Rect(node.X, node.Y, node.Width, node.Height)).ToArray();

            foreach (var target in nodes.Values)
                for (var index = 0; index < target.Definition.Inputs.Count; index++)
                {
                    if (!nodes.TryGetValue(target.Definition.Inputs[index], out var source))
                        continue;

                    var start = new Point(source.X + source.Width, source.Y + source.Height / 2);
                    var end = new Point(target.X, target.Y + target.Height * (index + 1) / (target.Definition.Inputs.Count + 1));
                    _paths[(target.Id, index)] = routing.Connect(source.Id, start, end,
                        new Vector(1, 0), new Vector(1, 0), obstacles);
                }

            _needsRouting = false;
        }

        foreach (var ((targetId, index), path) in _paths)
        {
            if (path.Length < 2)
                continue;

            var target = nodes[targetId];
            var source = nodes[target.Definition.Inputs[index]];
            var focused = source.IsSelected || target.IsSelected;
            var brush = Brush.Parse(focused ? "#239BBF" : "#90A9B0");
            GraphConnectionDrawing.DrawPath(context, new Pen(brush, focused ? 2 : 1.3), path);
            var slot = new FormattedText((index + 1).ToString(), CultureInfo.CurrentCulture,
                FlowDirection.LeftToRight, Typeface.Default, 10, brush);
            context.DrawText(slot, path[^1] - new Vector(17, 16));
        }

        var branches = _paths.GroupBy(pair => nodes[pair.Key.Target].Definition.Inputs[pair.Key.Slot])
            .Where(group => group.Count() > 1);

        foreach (var branch in branches)
            foreach (var point in branch.Where(pair => pair.Value.Length > 2).Select(pair => pair.Value[1]).Distinct())
                context.DrawEllipse(Brush.Parse("#90A9B0"), null, point, 3, 3);
    }
}
