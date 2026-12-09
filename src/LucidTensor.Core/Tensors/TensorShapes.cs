namespace LucidTensor.Core;

internal static class TensorShapes
{
    internal static bool AreEqual(IReadOnlyList<int> left, IReadOnlyList<int> right)
        => left.SequenceEqual(right);
}
