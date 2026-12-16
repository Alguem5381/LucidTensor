namespace LucidTensor.UI.Construction;

internal static class NetworkDraftLayout
{
    public static void Arrange(IReadOnlyList<NetworkNodeViewModel> nodes)
    {
        var ranks = new Dictionary<Guid, int>();
        var remaining = nodes.ToList();

        // Include disconnected nodes in the draft. Cycles stay visible even when they cannot be ranked.
        while (remaining.Count > 0)
        {
            var ready = remaining.Where(node => node.Definition.Inputs.All(ranks.ContainsKey)).ToArray();

            if (ready.Length == 0)
                break;

            foreach (var node in ready)
            {
                ranks[node.Id] = node.Definition.Inputs.Select(id => ranks[id] + 1).DefaultIfEmpty(0).Max();
                remaining.Remove(node);
            }
        }

        var lastRank = ranks.Values.DefaultIfEmpty(0).Max() + 1;

        foreach (var node in remaining)
            ranks[node.Id] = lastRank;

        // Place each parameter or constant near the first operation that consumes it.
        foreach (var node in nodes.Where(node => node.Definition.Inputs.Count == 0))
        {
            var consumers = nodes.Where(consumer => consumer.Definition.Inputs.Contains(node.Id)).ToArray();

            if (consumers.Length > 0)
                ranks[node.Id] = Math.Max(0, consumers.Min(consumer => ranks[consumer.Id]) - 1);
        }

        foreach (var layer in nodes.GroupBy(node => ranks[node.Id]))
        {
            var row = 0;

            foreach (var node in layer)
            {
                node.X = 48 + layer.Key * 320;
                node.Y = 110 + row++ * 180;
            }
        }
    }
}
