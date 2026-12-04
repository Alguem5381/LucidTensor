using System.Globalization;
using System.Runtime.CompilerServices;

using LucidTensor.IO.Interfaces;
using LucidTensor.IO.Models;

namespace LucidTensor.IO.Loaders;

public class CsvDatasetLoader : IDatasetLoader<DatasetSample>
{
    private readonly bool _hasHeader;
    private readonly int _inputCount;
    private readonly int _targetCount;

    public CsvDatasetLoader(int inputCount, int targetCount = 1, bool hasHeader = true)
    {
        if (inputCount <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(inputCount));
        }

        if (targetCount <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(targetCount));
        }

        _inputCount = inputCount;
        _targetCount = targetCount;
        _hasHeader = hasHeader;
    }

    public async IAsyncEnumerable<DatasetSample> LoadDataAsync(string filePath,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException("Arquivo CSV não encontrado.", filePath);
        }

        using StreamReader reader = new(filePath);
        int lineNumber = 0;

        if (_hasHeader && !reader.EndOfStream)
        {
            lineNumber++;
            await reader.ReadLineAsync(cancellationToken);
        }

        while (!reader.EndOfStream)
        {
            cancellationToken.ThrowIfCancellationRequested();

            lineNumber++;
            string? line = await reader.ReadLineAsync(cancellationToken);
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }

            string[] values = line.Split(',');
            if (values.Length != checked(_inputCount + _targetCount))
            {
                throw new FormatException($"Quantidade de colunas inválida na linha {lineNumber}.");
            }

            double[] inputs = ParseSlice(values, 0, _inputCount, lineNumber);
            double[] targets = ParseSlice(values, _inputCount, _targetCount, lineNumber);

            yield return new DatasetSample { Inputs = inputs, Targets = targets };
        }
    }

    private static double[] ParseSlice(string[] values, int startIndex, int count, int lineNumber)
    {
        double[] result = new double[count];
        for (int i = 0; i < count; i++)
        {
            result[i] = ParseValue(values[startIndex + i], startIndex + i, lineNumber);
        }

        return result;
    }

    private static double ParseValue(string text, int columnIndex, int lineNumber)
    {
        if (!double.TryParse(text, NumberStyles.Float,
                CultureInfo.InvariantCulture, out double value)
            || !double.IsFinite(value))
        {
            throw new FormatException(
                $"Valor inválido na linha {lineNumber}, coluna {columnIndex + 1}: {text}");
        }

        return value;
    }
}