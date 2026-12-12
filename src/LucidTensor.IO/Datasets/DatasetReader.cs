using LucidTensor.IO.Sources;

namespace LucidTensor.IO.Datasets;

/// <summary>Reads bounded content from a source and decodes it using the selected format.</summary>
public static class DatasetReader
{
    public static async Task<DatasetTable> ReadAsync(
        IDataSource source,
        IDatasetFormat format,
        DatasetReadOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new DatasetReadOptions();
        options.CheckSize(0, 0);
        await using var content = await source.OpenAsync(cancellationToken).ConfigureAwait(false);

        if (content.MediaType is "text/html" or "application/xhtml+xml")
            throw new FormatException("O link retornou uma página HTML. Use o endereço direto do CSV ou JSON, como a opção Raw do GitHub.");

        // Buffer once: preview and subsequent epochs use the same imported records, even if a URL changes.
        using var buffer = new MemoryStream();
        var block = new byte[81920];

        while (true)
        {
            var read = await content.Stream.ReadAsync(block, cancellationToken).ConfigureAwait(false);

            if (read == 0)
                break;

            if (buffer.Length + read > options.MaximumBytes)
                throw new FormatException($"O arquivo excede o limite de {options.MaximumBytes / 1024 / 1024} MiB desta importação.");

            buffer.Write(block, 0, read);
        }

        buffer.Position = 0;
        var table = await format.ReadAsync(buffer, options, cancellationToken).ConfigureAwait(false);

        if (table.Rows.Count == 0 || table.Fields.Count == 0)
            throw new FormatException("O arquivo não contém registros e campos para importar.");

        return table;
    }
}
