using Avalonia;
using Avalonia.Media;

namespace LucidTensor.UI.Controls.Graphs;

internal static class GraphConnectionDrawing
{
    public static void DrawPath(DrawingContext context, Pen pen, IReadOnlyList<Point> points)
    {
        if (points.Count < 2)
            return;

        var geometry = new StreamGeometry();

        using (var path = geometry.Open())
        {
            path.BeginFigure(points[0], false);

            foreach (var point in points.Skip(1))
                path.LineTo(point);

            path.EndFigure(false);
        }

        // A narrow background separates crossings without assigning them a shared junction.
        context.DrawGeometry(null, new Pen(Brush.Parse("#F7FAFA"), pen.Thickness + 3), geometry);
        context.DrawGeometry(null, pen, geometry);

        var end = points[^1];
        var direction = new Vector(end.X - points[^2].X, end.Y - points[^2].Y);

        if (direction.Length == 0)
            return;

        direction /= direction.Length;
        var perpendicular = new Vector(-direction.Y, direction.X);
        context.DrawLine(pen, end - direction * 7 + perpendicular * 4, end);
        context.DrawLine(pen, end - direction * 7 - perpendicular * 4, end);
    }

}
