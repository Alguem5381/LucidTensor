namespace LucidTensor.IO.Sources;

/// <summary>A named source that opens content independently of its file format.</summary>
public interface IDataSource
{
    string Name { get; }
    /// <summary>Opens content owned by the caller, which must dispose it after reading.</summary>
    Task<SourceContent> OpenAsync(CancellationToken cancellationToken = default);
}
