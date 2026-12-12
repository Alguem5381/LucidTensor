using System.Text.Json;

namespace LucidTensor.IO.Datasets;

/// <summary>Reads an array of records, optionally selected by a JSON Pointer. Nested values become separate fields.</summary>
public sealed class JsonDatasetFormat(string recordsPointer = "") : IDatasetFormat
{
    public async Task<DatasetTable> ReadAsync(
        Stream stream,
        DatasetReadOptions options,
        CancellationToken cancellationToken = default)
    {
        using var document = await JsonDocument.ParseAsync(stream, cancellationToken: cancellationToken).ConfigureAwait(false);
        var records = Select(document.RootElement);

        if (records.ValueKind != JsonValueKind.Array)
            throw new FormatException("Selecione um array de registros no JSON. Para um objeto como {\"data\":[...]}, informe /data.");

        var fields = new Dictionary<string, DatasetField>();
        var recordsByKey = new List<Dictionary<string, string?>>();

        foreach (var record in records.EnumerateArray())
        {
            cancellationToken.ThrowIfCancellationRequested();
            var values = new Dictionary<string, string?>();
            Flatten(record, "", "", values, fields, options, cancellationToken);
            options.CheckSize(recordsByKey.Count + 1, fields.Count);
            recordsByKey.Add(values);
        }

        var orderedFields = fields.Values.ToArray();
        var rows = recordsByKey.Select((record, index) => new DatasetRow(index + 1,
            Array.AsReadOnly(orderedFields.Select(field => record.GetValueOrDefault(field.Key)).ToArray()))).ToArray();

        return new DatasetTable(Array.AsReadOnly(orderedFields), Array.AsReadOnly(rows));
    }

    private JsonElement Select(JsonElement root)
    {
        if (recordsPointer.Length == 0)
            return root;

        if (!recordsPointer.StartsWith('/'))
            throw new FormatException("O caminho dos registros deve começar com /, como /data, ou ficar vazio para um array na raiz.");

        foreach (var part in recordsPointer[1..].Split('/'))
        {
            var key = part.Replace("~1", "/").Replace("~0", "~");

            if (root.ValueKind == JsonValueKind.Object && root.TryGetProperty(key, out var child))
                root = child;
            else if (root.ValueKind == JsonValueKind.Array &&
                int.TryParse(key, out var index) &&
                index >= 0 &&
                index < root.GetArrayLength())
                root = root[index];
            else
                throw new FormatException($"O JSON não contém o caminho de registros «{recordsPointer}».");
        }

        return root;
    }

    private static void Flatten(
        JsonElement element,
        string key,
        string name,
        Dictionary<string, string?> values,
        Dictionary<string, DatasetField> fields,
        DatasetReadOptions options,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();

        if (element.ValueKind == JsonValueKind.Object)
        {
            foreach (var property in element.EnumerateObject())
            {
                var part = property.Name.Replace("~", "~0").Replace("/", "~1");
                Flatten(
                    property.Value,
                    key + "/" + part,
                    name.Length == 0 ? property.Name : name + "." + property.Name,
                    values,
                    fields,
                    options,
                    cancellationToken);
            }

            return;
        }

        if (element.ValueKind == JsonValueKind.Array)
        {
            var index = 0;

            foreach (var item in element.EnumerateArray())
            {
                Flatten(item, key + "/" + index, name + $"[{index}]", values, fields, options, cancellationToken);
                index++;
            }

            return;
        }

        var value = element.ValueKind switch
        {
            JsonValueKind.Null => null,
            JsonValueKind.String => element.GetString(),
            _ => element.GetRawText()
        };

        if (!values.TryAdd(key, value))
            throw new FormatException($"O JSON repete o campo «{name}» dentro de um registro.");

        options.CheckSize(1, fields.Count + (fields.ContainsKey(key) ? 0 : 1));
        fields.TryAdd(key, new DatasetField(key, name.Length == 0 ? "Valor" : name));
    }
}
