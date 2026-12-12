using Avalonia;

using LucidTensor.UI.Playback.Graph;

namespace LucidTensor.UI.Playback.Layout;

internal static class PlaybackLayout
{
    private const double GroupGap = 80;

    public static void Arrange(PlaybackGraph graph)
    {
        var forwardOperations = graph.Steps.Where(step => step.Phase is PlaybackPhase.Forward or PlaybackPhase.Loss)
            .SelectMany(step => step.Calculations).ToArray();
        var forward = new OperationGraphLayout(forwardOperations, true);
        var backward = graph.Steps.Where(step => step.ForwardOutput is not null)
            .ToDictionary(step => step, step => new OperationGraphLayout(step.Calculations, false));

        forward.Measure();
        forward.Arrange(0, 40);
        var placedGroups = new List<Rect>();

        foreach (var (step, layout) in backward.OrderBy(pair => forward.Ranks[pair.Key.ForwardOutput!]))
        {
            layout.Measure();
            var rank = forward.Ranks[step.ForwardOutput!] - 2;
            var top = Math.Max(40, 40 + forward.LayerCenter(rank) - layout.Height / 2);
            var bounds = new Rect(-GroupGap - layout.Width, top, layout.Width, layout.Height);

            // Grow to the left only where a neighbouring derivation already occupies this band.
            while (true)
            {
                var collisions = placedGroups.Where(existing =>
                    existing.Inflate(GroupGap / 2).Intersects(bounds.Inflate(GroupGap / 2))).ToArray();

                if (collisions.Length == 0)
                    break;

                bounds = bounds.WithX(collisions.Min(existing => existing.Left) - GroupGap - layout.Width);
            }

            layout.Arrange(bounds.X, bounds.Y);
            placedGroups.Add(bounds);
        }

        var lowestGroup = placedGroups.Select(bounds => bounds.Bottom).DefaultIfEmpty(0).Max();
        var bottom = Math.Max(40 + forward.Height, lowestGroup) + GroupGap;

        foreach (var step in graph.Steps.Where(step => step.Calculations.Count > 0 && step.ForwardOutput is null &&
                     step.Phase == PlaybackPhase.Backward))
        {
            var layout = new OperationGraphLayout(step.Calculations, false);
            layout.Measure();
            layout.Arrange(-GroupGap - layout.Width, bottom);
            bottom += layout.Height + GroupGap;
        }

        ParameterUpdateLayout.Arrange(graph);

        // Keep a margin for connections that run around the outside of a derivation.
        var offset = 56 - graph.Tensors.Select(tensor => Math.Min(tensor.X, tensor.UpdatePosition?.X ?? tensor.X)).DefaultIfEmpty(0).Min();

        foreach (var tensor in graph.Tensors)
        {
            tensor.X += offset;
            tensor.RestPosition = new Point(tensor.X, tensor.Y);

            if (tensor.UpdatePosition is { } position)
                tensor.UpdatePosition = position + new Vector(offset, 0);
        }

        foreach (var operation in graph.Steps.SelectMany(step => step.Calculations))
            operation.X += offset;
    }
}
