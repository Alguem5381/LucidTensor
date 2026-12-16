using Avalonia.Platform.Storage;

using LucidTensor.IO.Sources;

namespace LucidTensor.UI.Data;

// The picker grants access to a stream; no physical path is required on mobile or browser hosts.
internal sealed class StorageFileSource(IStorageFile file) : IDataSource
{
    public string Name => file.Name;
    public async Task<SourceContent> OpenAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var stream = await file.OpenReadAsync();

        if (cancellationToken.IsCancellationRequested)
        {
            await stream.DisposeAsync();
            cancellationToken.ThrowIfCancellationRequested();
        }

        return new SourceContent(stream);
    }
}
