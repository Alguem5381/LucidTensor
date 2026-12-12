namespace LucidTensor.IO.Datasets;

/// <summary>Decodes records without choosing which fields feed the network. The input stream remains open.</summary>
public interface IDatasetFormat
{
    Task<DatasetTable> ReadAsync(
        Stream stream,
        DatasetReadOptions options,
        CancellationToken cancellationToken = default);
}
