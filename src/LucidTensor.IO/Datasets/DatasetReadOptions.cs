namespace LucidTensor.IO.Datasets;

/// <summary>Limits for an in-memory dataset import. Exceeding a limit rejects the import instead of truncating it.</summary>
public sealed record DatasetReadOptions(
    int MaximumBytes = 64 * 1024 * 1024,
    int MaximumRows = 100_000,
    int MaximumValues = 1_000_000,
    bool SkipInvalidRows = false,
    int MaximumFields = 1024)
{
    internal void CheckSize(int rows, int columns)
    {
        if (MaximumBytes <= 0 || MaximumRows <= 0 || MaximumValues <= 0 || MaximumFields <= 0)
            throw new ArgumentOutOfRangeException(nameof(MaximumBytes), "Os limites devem ser positivos.");

        if (columns > MaximumFields)
            throw new FormatException($"Os dados excedem o limite de {MaximumFields} campos desta importação.");

        if (rows > MaximumRows || (long)rows * columns > MaximumValues)
            throw new FormatException($"Os dados excedem o limite de {MaximumRows} registros ou {MaximumValues} valores desta importação.");
    }
}
