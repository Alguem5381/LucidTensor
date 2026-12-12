using Avalonia;

using LucidTensor.UI.Playback.Graph;

namespace LucidTensor.UI.Playback.Layout;

internal static class ParameterUpdateLayout
{
    private const double Gap = 48;

    public static void Arrange(PlaybackGraph graph)
    {
        var updates = graph.Steps.Where(step => step.Phase == PlaybackPhase.Update)
            .SelectMany(step => step.Calculations).ToArray();
        var forward = graph.Steps.Where(step => step.Phase is PlaybackPhase.Forward or PlaybackPhase.Loss)
            .SelectMany(step => step.Calculations).ToArray();
        var occupied = forward.SelectMany(operation => operation.Inputs.Append(operation.Output)).Distinct()
            .Select(tensor => new Rect(tensor.X, tensor.Y, tensor.Width, tensor.Height))
            .Concat(forward.Select(operation => new Rect(operation.X, operation.Y, operation.Width, operation.Height))).ToList();

        foreach (var operation in updates)
        {
            var parameter = operation.Inputs[0];
            var gradient = operation.Inputs[1];
            var bounds = new Rect(
                parameter.X - Gap - gradient.Width,
                parameter.Y + (parameter.Height - gradient.Height) / 2,
                gradient.Width,
                gradient.Height);

            while (occupied.Any(rect => rect.Inflate(12).Intersects(bounds)))
                bounds = bounds.WithX(occupied.Where(rect => rect.Inflate(12).Intersects(bounds))
                    .Min(rect => rect.Left) - Gap - gradient.Width);

            gradient.UpdatePosition = bounds.Position;
            occupied.Add(bounds);
        }

        foreach (var operation in updates)
        {
            var parameter = operation.Inputs[0];
            var gradient = operation.Inputs[1];
            var position = gradient.UpdatePosition!.Value;
            var output = operation.Output;
            var top = Math.Max(parameter.Y + parameter.Height, position.Y + gradient.Height) + Gap;
            var bounds = new Rect(position.X, top, Math.Max(output.Width, operation.Width),
                operation.Height + Gap + output.Height);

            // Keep update calculations beside their parameter without overlapping other parameter-gradient pairs.
            while (occupied.Any(rect => rect.Inflate(12).Intersects(bounds)))
                bounds = bounds.WithX(occupied.Where(rect => rect.Inflate(12).Intersects(bounds))
                    .Min(rect => rect.Left) - Gap - bounds.Width);

            operation.IsVertical = true;
            operation.X = bounds.Center.X - operation.Width / 2;
            operation.Y = top;
            output.X = bounds.Center.X - output.Width / 2;
            output.Y = top + operation.Height + Gap;
            occupied.Add(bounds);
        }
    }

    public static void Present(PlaybackGraph graph, bool updating)
    {
        foreach (var tensor in graph.Tensors)
        {
            var position = updating && tensor.UpdatePosition is { } docked ? docked : tensor.RestPosition;
            tensor.X = position.X;
            tensor.Y = position.Y;
        }
    }
}
