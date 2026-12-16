namespace LucidTensor.Core;

/// <summary>When a node is yielded relative to its children in a depth-first traversal.</summary>
public enum TraversalOrder
{
    /// <summary>Yields the node before visiting its children.</summary>
    PreOrder,
    /// <summary>Yields the node after visiting its children.</summary>
    PostOrder
}

/// <summary>Depth-first traversal of graphs using a caller-provided child selector.</summary>
public static class GraphTraversal
{
    /// <summary>Yields each reachable node once, following the supplied child order.</summary>
    /// <typeparam name="T">The node type.</typeparam>
    /// <param name="root">The node at which traversal starts.</param>
    /// <param name="getChildren">Selects a node's children; returns an empty sequence for a leaf.</param>
    /// <param name="order">Whether to yield a node before or after its children. Defaults to post-order.</param>
    /// <param name="comparer">Node equality; defaults to <see cref="EqualityComparer{T}.Default"/>.</param>
    /// <returns>A deferred sequence that starts a new traversal on each enumeration.</returns>
    /// <remarks>
    /// Cycles are not expanded again. For cyclic graphs, post-order is not a topological ordering.
    /// </remarks>
    public static IEnumerable<T> Traverse<T>(
        T root,
        Func<T, IEnumerable<T>> getChildren,
        TraversalOrder order = TraversalOrder.PostOrder,
        IEqualityComparer<T>? comparer = null) where T : notnull
    {
        ArgumentNullException.ThrowIfNull(root);
        ArgumentNullException.ThrowIfNull(getChildren);

        if (!Enum.IsDefined(order))
            throw new ArgumentOutOfRangeException(nameof(order));

        return Enumerate();

        IEnumerable<T> Enumerate()
        {
            var visited = new HashSet<T>(comparer);
            var pending = new Stack<(T Node, bool Expanded)>();
            pending.Push((root, false));

            while (pending.TryPop(out var entry))
            {
                if (entry.Expanded)
                {
                    yield return entry.Node;
                    continue;
                }

                if (!visited.Add(entry.Node))
                    continue;

                if (order == TraversalOrder.PreOrder)
                    yield return entry.Node;
                else
                    // O lembrete entrega o pai depois de percorrer seus filhos.
                    pending.Push((entry.Node, true));

                // A pilha inverte a inserção; empilhar ao contrário preserva a ordem fornecida.
                foreach (var child in getChildren(entry.Node).Reverse())
                    pending.Push((child, false));
            }
        }
    }
}
