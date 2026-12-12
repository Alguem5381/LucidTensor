namespace LucidTensor.UI.Training;

public readonly record struct CurvePoint(double X, double Y);

internal static class ChartSampling
{
    // Preserve extrema and endpoints so long runs remain readable without hiding spikes.
    public static IReadOnlyList<CurvePoint> Reduce(IReadOnlyList<CurvePoint> points, int limit = 2000)
    {
        if (points.Count <= limit)
            return points;

        var result = new List<CurvePoint>(limit) { points[0] };
        var buckets = (limit - 2) / 2;

        for (var bucket = 0; bucket < buckets; bucket++)
        {
            var start = 1 + (long)bucket * (points.Count - 2) / buckets;
            var end = 1 + (long)(bucket + 1) * (points.Count - 2) / buckets;
            var minimum = (int)start;
            var maximum = (int)start;

            for (var index = (int)start; index < end; index++)
            {
                if (points[index].Y < points[minimum].Y)
                    minimum = index;

                if (points[index].Y > points[maximum].Y)
                    maximum = index;
            }

            result.Add(points[Math.Min(minimum, maximum)]);

            if (minimum != maximum)
                result.Add(points[Math.Max(minimum, maximum)]);
        }

        result.Add(points[^1]);

        return result;
    }
}
