namespace LucidTensor.IO.Sources;

/// <summary>Downloads a public HTTP or HTTPS resource. The caller may supply a reusable HTTP client.</summary>
public sealed class HttpDataSource : IDataSource
{
    private static readonly HttpClient SharedClient = new() { Timeout = TimeSpan.FromSeconds(30) };
    private readonly Uri _address;
    private readonly HttpClient _client;
    public string Name => _address.GetLeftPart(UriPartial.Path);

    public HttpDataSource(Uri address, HttpClient? client = null)
    {
        ArgumentNullException.ThrowIfNull(address);

        if (!address.IsAbsoluteUri || address.Scheme is not ("http" or "https"))
            throw new ArgumentException("Use um link HTTP ou HTTPS direto para os dados.", nameof(address));

        _address = address;
        _client = client ?? SharedClient;
    }

    public async Task<SourceContent> OpenAsync(CancellationToken cancellationToken = default)
    {
        var response = await _client.GetAsync(_address, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
            .ConfigureAwait(false);

        try
        {
            response.EnsureSuccessStatusCode();
            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);

            return new SourceContent(stream, response.Content.Headers.ContentType?.MediaType, response);
        }
        catch
        {
            response.Dispose();
            throw;
        }
    }
}
