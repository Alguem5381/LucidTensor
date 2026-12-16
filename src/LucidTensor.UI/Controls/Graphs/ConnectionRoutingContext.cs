using Avalonia;

namespace LucidTensor.UI.Controls.Graphs;

// Shared trunks are allowed only for the same signal. Other connections reserve separate lanes.
internal sealed class ConnectionRoutingContext
{
    private readonly List<(object Signal, Point[] Points)> _routes = [];

    public Point[] Connect(
        object signal,
        Point start,
        Point end,
        Vector departure,
        Vector arrival,
        IReadOnlyList<Rect> obstacles,
        double portLength = 20,
        double? departureLength = null)
    {
        var occupied = _routes.Where(route => !Equals(route.Signal, signal)).Select(route => route.Points).ToArray();
        var path = OrthogonalConnectionRouter.Connect(start, end, departure, arrival, obstacles,
            portLength, departureLength, occupied);

        if (path.Length > 0)
            _routes.Add((signal, path));

        return path;
    }
}
