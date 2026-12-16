namespace LucidTensor.IO.Sources;

/// <summary>An opened stream and its optional media type, disposed together with its underlying response.</summary>
public sealed class SourceContent(Stream stream, string? mediaType = null, IDisposable? owner = null) : IAsyncDisposable
{
    public Stream Stream { get; } = stream;
    public string? MediaType { get; } = mediaType;

    public async ValueTask DisposeAsync()
    {
        try
        {
            await Stream.DisposeAsync().ConfigureAwait(false);
        }
        finally
        {
            owner?.Dispose();
        }
    }
}
