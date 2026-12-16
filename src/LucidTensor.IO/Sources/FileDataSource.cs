namespace LucidTensor.IO.Sources;

/// <summary>Reads a file accessible through a physical file-system path.</summary>
public sealed class FileDataSource(string path) : IDataSource
{
    public string Name => Path.GetFileName(path);
    public Task<SourceContent> OpenAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 81920, useAsync: true);

        return Task.FromResult(new SourceContent(stream));
    }
}
