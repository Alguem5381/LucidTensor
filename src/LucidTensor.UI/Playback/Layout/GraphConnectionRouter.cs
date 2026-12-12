using Avalonia;

using LucidTensor.UI.Controls.Graphs;

using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Layout;

// Routes use the free channels around cards. Input slots stay distinct, including repeated operands.
internal static class GraphConnectionRouter
{
    private const double LaneSpacing = 6;
    private const int LaneCount = 5;

    public static Point[][] ForOperation(
        OperationViewModel operation,
        IReadOnlyList<Rect> obstacles,
        ConnectionRoutingContext? routing = null)
    {
        var direction = operation.IsVertical ? new Vector(0, 1) : new Vector(1, 0);
        var paths = new List<Point[]>();
        var slotOrder = Enumerable.Range(0, operation.Inputs.Count)
            .OrderBy(index => operation.IsVertical
                ? operation.Inputs[index].X + operation.Inputs[index].Width / 2
                : operation.Inputs[index].Y + operation.Inputs[index].Height / 2).ToArray();

        for (var index = 0; index < operation.Inputs.Count; index++)
        {
            var input = operation.Inputs[index];
            var start = operation.IsVertical
                ? new Point(input.X + input.Width / 2, input.Y + input.Height)
                : new Point(input.X + input.Width, input.Y + input.Height / 2);
            var slot = (Array.IndexOf(slotOrder, index) + 1.0) / (operation.Inputs.Count + 1);
            var end = operation.IsVertical
                ? new Point(operation.X + operation.Width * slot, operation.Y)
                : new Point(operation.X, operation.Y + operation.Height * slot);
            var peers = obstacles.Where(rect => operation.IsVertical
                    ? rect.Bottom == input.Y + input.Height && rect.Height == input.Height
                    : rect.Right == input.X + input.Width && rect.Width == input.Width)
                .OrderBy(rect => operation.IsVertical ? rect.X : rect.Y).ToArray();
            var lane = Array.FindIndex(peers, rect => rect.X == input.X && rect.Y == input.Y);
            var departureLength = 12 + Math.Max(0, lane) % LaneCount * LaneSpacing;
            paths.Add(routing is null
                ? OrthogonalConnectionRouter.Connect(start, end, direction, direction, obstacles, departureLength: departureLength)
                : routing.Connect(input, start, end, direction, direction, obstacles, departureLength: departureLength));
        }

        var output = operation.Output;
        var exit = operation.IsVertical
            ? new Point(operation.X + operation.Width / 2, operation.Y + operation.Height)
            : new Point(operation.X + operation.Width, operation.Y + operation.Height / 2);
        var entry = operation.IsVertical
            ? new Point(output.X + output.Width / 2, output.Y)
            : new Point(output.X, output.Y + output.Height / 2);
        paths.Add(routing is null
            ? OrthogonalConnectionRouter.Connect(exit, entry, direction, direction, obstacles)
            : routing.Connect(output, exit, entry, direction, direction, obstacles));

        return paths.ToArray();
    }

    public static Point[] Between(TensorViewModel source, TensorViewModel target, IReadOnlyList<Rect> obstacles)
    {
        // Keep reuse connections separate from the calculation ports on the left and right of results.
        var upward = target.Y + target.Height / 2 <= source.Y + source.Height / 2;
        var start = new Point(source.X + source.Width / 2, upward ? source.Y : source.Y + source.Height);
        var end = new Point(target.X, target.Y + target.Height / 2);

        return OrthogonalConnectionRouter.Connect(start, end, new Vector(0, upward ? -1 : 1), new Vector(1, 0), obstacles, portLength: 12);
    }

}
