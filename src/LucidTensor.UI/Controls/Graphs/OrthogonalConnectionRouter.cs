using Avalonia;

namespace LucidTensor.UI.Controls.Graphs;

// Finds orthogonal routes through the free channels around rectangular nodes.
internal static class OrthogonalConnectionRouter
{
    private const double Clearance = 10;

    public static Point[] Connect(
        Point start,
        Point end,
        Vector departure,
        Vector arrival,
        IReadOnlyList<Rect> obstacles,
        double portLength = 20,
        double? departureLength = null,
        IReadOnlyList<Point[]>? occupiedPaths = null)
    {
        var from = start + departure * (departureLength ?? portLength);
        var to = end - arrival * portLength;
        var path = FindPath(from, to, obstacles, departure, occupiedPaths ?? []);

        return path.Count == 0 ? [] : [start, .. path, end];
    }

    private static IReadOnlyList<Point> FindPath(
        Point start,
        Point end,
        IReadOnlyList<Rect> obstacles,
        Vector departure,
        IReadOnlyList<Point[]> occupiedPaths)
    {
        var blocked = obstacles.Select(rect => rect.Inflate(Clearance)).ToArray();
        var reserved = occupiedPaths.SelectMany(path => path.Zip(path.Skip(1), (first, second) => (Start: first, End: second))).ToArray();
        var columns = blocked.SelectMany(rect => new[] { rect.Left, rect.Right })
            .Concat(reserved.Where(segment => segment.Start.X == segment.End.X)
                .SelectMany(segment => new[] { segment.Start.X - 8, segment.Start.X + 8 }))
            .Append(start.X).Append(end.X).Distinct().Order().ToArray();
        var rows = blocked.SelectMany(rect => new[] { rect.Top, rect.Bottom })
            .Concat(reserved.Where(segment => segment.Start.Y == segment.End.Y)
                .SelectMany(segment => new[] { segment.Start.Y - 8, segment.Start.Y + 8 }))
            .Append(start.Y).Append(end.Y).Distinct().Order().ToArray();
        var first = (X: Array.IndexOf(columns, start.X), Y: Array.IndexOf(rows, start.Y), Direction: 0);
        var pending = new PriorityQueue<(int X, int Y, int Direction), double>();
        var costs = new Dictionary<(int X, int Y, int Direction), double> { [first] = 0 };
        var previous = new Dictionary<(int X, int Y, int Direction), (int X, int Y, int Direction)>();
        pending.Enqueue(first, 0);

        while (pending.TryDequeue(out var current, out _))
        {
            var point = new Point(columns[current.X], rows[current.Y]);

            if (point == end)
            {
                var path = new List<Point> { point };

                while (previous.TryGetValue(current, out var parent))
                {
                    current = parent;
                    path.Add(new Point(columns[current.X], rows[current.Y]));
                }

                path.Reverse();

                return Simplify(path);
            }

            foreach (var (dx, dy) in new[] { (-1, 0), (1, 0), (0, -1), (0, 1) })
            {
                var x = current.X + dx;
                var y = current.Y + dy;

                if (x < 0 || x >= columns.Length || y < 0 || y >= rows.Length)
                    continue;

                var next = new Point(columns[x], rows[y]);

                if (blocked.Any(rect => Crosses(point, next, rect)))
                    continue;

                var direction = dx == 0 ? 2 : 1;
                var state = (X: x, Y: y, Direction: direction);
                var distance = Math.Abs(next.X - point.X) + Math.Abs(next.Y - point.Y);
                var bend = current.Direction != 0 && current.Direction != direction ? 24 : 0;

                // Prefer bends near the source; occupied paths carry a separate overlap penalty.
                var laneDistance = departure.X != 0 && dx == 0 ? Math.Abs(point.X - start.X)
                    : departure.Y != 0 && dy == 0 ? Math.Abs(point.Y - start.Y) : 0;
                var overlap = reserved.Sum(segment => OverlapCost(point, next, segment.Start, segment.End));
                var cost = costs[current] + distance + bend + distance * laneDistance * .005 + overlap;

                if (costs.TryGetValue(state, out var existing) && existing <= cost)
                    continue;

                costs[state] = cost;
                previous[state] = current;
                var remaining = Math.Abs(end.X - next.X) + Math.Abs(end.Y - next.Y);
                pending.Enqueue(state, cost + remaining);
            }
        }

        // Overlapping ports cannot be routed safely; omit the connection rather than cross a card.
        return [];
    }

    private static double OverlapCost(Point start, Point end, Point otherStart, Point otherEnd)
    {
        var vertical = start.X == end.X;

        if (vertical != (otherStart.X == otherEnd.X))
            return 0;

        var separation = vertical ? Math.Abs(start.X - otherStart.X) : Math.Abs(start.Y - otherStart.Y);

        if (separation >= 8)
            return 0;

        var overlap = vertical
            ? Math.Min(Math.Max(start.Y, end.Y), Math.Max(otherStart.Y, otherEnd.Y)) - Math.Max(Math.Min(start.Y, end.Y), Math.Min(otherStart.Y, otherEnd.Y))
            : Math.Min(Math.Max(start.X, end.X), Math.Max(otherStart.X, otherEnd.X)) - Math.Max(Math.Min(start.X, end.X), Math.Min(otherStart.X, otherEnd.X));

        return Math.Max(0, overlap) * (8 - separation) * 100;
    }

    private static bool Crosses(Point start, Point end, Rect rect)
        => start.X == end.X
            ? start.X > rect.Left &&
                start.X < rect.Right &&
                Math.Max(start.Y, end.Y) > rect.Top &&
                Math.Min(start.Y, end.Y) < rect.Bottom
            : start.Y > rect.Top &&
                start.Y < rect.Bottom &&
                Math.Max(start.X, end.X) > rect.Left &&
                Math.Min(start.X, end.X) < rect.Right;

    private static IReadOnlyList<Point> Simplify(IReadOnlyList<Point> points)
    {
        var result = new List<Point>();

        foreach (var point in points)
        {
            if (result.Count >= 2)
            {
                var first = result[^2];
                var last = result[^1];

                if (first.X == last.X && last.X == point.X || first.Y == last.Y && last.Y == point.Y)
                    result.RemoveAt(result.Count - 1);
            }

            result.Add(point);
        }

        return result;
    }
}
