using System.Text;

namespace LucidTensor.IO.Datasets;

/// <summary>Reads delimited records, including quoted separators, escaped quotes and multiline fields.</summary>
public sealed class CsvDatasetFormat(char separator = ',', bool hasHeader = true) : IDatasetFormat
{
    public async Task<DatasetTable> ReadAsync(
        Stream stream,
        DatasetReadOptions options,
        CancellationToken cancellationToken = default)
    {
        if (separator is '"' or '\r' or '\n' or '\0')
            throw new ArgumentException("O separador do CSV não pode ser aspas nem quebra de linha.", nameof(separator));

        using var reader = new StreamReader(stream, new UTF8Encoding(false, true), true, leaveOpen: true);
        var text = await reader.ReadToEndAsync(cancellationToken).ConfigureAwait(false);
        using var records = Parse(text, options, cancellationToken).GetEnumerator();

        if (!records.MoveNext())
            return new DatasetTable([], []);

        var first = records.Current;
        var fields = first.Values.Select((value, index) => new DatasetField($"column:{index}",
            hasHeader && !string.IsNullOrWhiteSpace(value) ? value : $"Coluna {index + 1}")).ToArray();
        options.CheckSize(0, fields.Length);
        var rows = new List<DatasetRow>();
        var issues = new List<DatasetIssue>();

        if (!hasHeader)
            Add(first);

        while (records.MoveNext())
            Add(records.Current);

        return new DatasetTable(Array.AsReadOnly(fields), rows.AsReadOnly()) { Issues = issues.AsReadOnly() };

        void Add(ParsedRecord record)
        {
            options.CheckSize(rows.Count + issues.Count + 1, fields.Length);

            if (record.Values.Count != fields.Length)
            {
                var reason = $"A linha {record.Line} tem {record.Values.Count} campos; eram esperados {fields.Length}.";

                if (!options.SkipInvalidRows)
                    throw new FormatException(reason);

                issues.Add(new DatasetIssue(record.Line, reason));

                return;
            }

            rows.Add(new DatasetRow(record.Line, record.Values));
        }
    }

    private IEnumerable<ParsedRecord> Parse(string text, DatasetReadOptions options, CancellationToken cancellationToken)
    {
        var field = new StringBuilder();
        var fields = new List<string?>();
        var quoted = false;
        var afterQuote = false;
        var dirty = false;
        var line = 1;
        var startLine = 1;

        for (var index = 0; index < text.Length; index++)
        {
            if (index % 4096 == 0)
                cancellationToken.ThrowIfCancellationRequested();

            var character = text[index];

            if (quoted)
            {
                if (character == '"')
                {
                    if (index + 1 < text.Length && text[index + 1] == '"')
                    {
                        field.Append('"');
                        index++;
                    }
                    else
                    {
                        quoted = false;
                        afterQuote = true;
                    }
                }
                else
                    field.Append(character);
            }
            else if (character == separator)
            {
                options.CheckSize(0, fields.Count + 2);
                fields.Add(field.ToString());
                field.Clear();
                afterQuote = false;
                dirty = true;
            }
            else if (character is '\r' or '\n')
            {
                if (dirty || fields.Count > 0)
                {
                    fields.Add(field.ToString());
                    yield return new ParsedRecord(startLine, fields.ToArray());
                }

                fields.Clear();
                field.Clear();
                afterQuote = dirty = false;

                if (character == '\r' && index + 1 < text.Length && text[index + 1] == '\n')
                    index++;

                line++;
                startLine = line;
                continue;
            }
            else if (afterQuote)
            {
                if (!char.IsWhiteSpace(character))
                    throw new FormatException($"CSV inválido na linha {line}: há texto depois do fechamento das aspas.");
            }
            else if (character == '"')
            {
                if (field.Length > 0)
                    throw new FormatException($"CSV inválido na linha {line}: aspas no meio de um campo sem escape.");

                quoted = dirty = true;
            }
            else
            {
                field.Append(character);
                dirty |= !char.IsWhiteSpace(character);
            }

            if (character == '\n' || character == '\r' && (index + 1 == text.Length || text[index + 1] != '\n'))
                line++;
        }

        if (quoted)
            throw new FormatException($"CSV inválido: o campo iniciado na linha {startLine} não fecha as aspas.");

        if (dirty || fields.Count > 0)
        {
            fields.Add(field.ToString());
            yield return new ParsedRecord(startLine, fields.ToArray());
        }
    }

    private sealed record ParsedRecord(int Line, IReadOnlyList<string?> Values);
}
