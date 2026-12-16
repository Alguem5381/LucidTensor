using System.Collections.ObjectModel;

using LucidTensor.Core;

namespace LucidTensor.IO.Datasets;

/// <summary>Maps records to named input and target tensors, with explicit value replacement and categorical encoding.</summary>
public static class DatasetMapper
{
    /// <summary>Maps valid records, splits them, and fits categorical encodings on training records only.</summary>
    /// <remarks>Omitting split options assigns all valid records to training. Unknown holdout categories are reported rather than fitted from held-out data.</remarks>
    public static TrainingDataset Map(
        string name,
        DatasetTable table,
        IReadOnlyList<TensorMapping> inputMappings,
        IReadOnlyList<TensorMapping> targetMappings,
        Network network,
        IReadOnlyList<FieldTransform>? transforms = null,
        DatasetMappingOptions? options = null,
        CancellationToken cancellationToken = default,
        DatasetSplitOptions? splitOptions = null,
        IReadOnlyList<PredictionTask>? tasks = null)
    {
        ArgumentNullException.ThrowIfNull(table);
        ArgumentNullException.ThrowIfNull(inputMappings);
        ArgumentNullException.ThrowIfNull(targetMappings);
        ArgumentNullException.ThrowIfNull(network);

        options ??= new DatasetMappingOptions();

        if (options.DecimalSeparator is not ('.' or ','))
            throw new ArgumentException("Escolha ponto ou vírgula como separador decimal.");

        ValidateNodes(inputMappings, network.Inputs, "entrada");
        ValidateNodes(targetMappings, network.Outputs, "alvo");
        var fieldIndices = table.Fields.Select((field, index) => (field.Key, index)).ToDictionary(item => item.Key, item => item.index);
        var selected = inputMappings.Concat(targetMappings).SelectMany(mapping => mapping.Fields).Distinct().ToArray();
        var rules = (transforms ?? []).ToDictionary(transform => transform.FieldKey);

        foreach (var field in selected)
            if (!fieldIndices.ContainsKey(field))
                throw new FormatException($"O campo «{field}» não existe nos dados.");

        var issues = table.Issues.ToList();
        var prepared = new List<PreparedRow>();

        foreach (var row in table.Rows)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var cells = new Dictionary<string, PreparedCell>();

            foreach (var key in selected)
            {
                var index = fieldIndices[key];
                var text = index < row.Values.Count ? row.Values[index] : null;
                rules.TryGetValue(key, out var rule);
                text = DatasetValues.Transform(text, rule?.Replacements);
                var missing = string.IsNullOrWhiteSpace(text);
                var number = 0f;
                var valid = !missing && (rule?.Encoding == FieldEncoding.OneHot ||
                    DatasetValues.TryNumber(text, options.DecimalSeparator, out number));

                if (valid)
                {
                    cells[key] = new PreparedCell(number, rule?.Encoding == FieldEncoding.OneHot ? text : null);
                    continue;
                }

                var reason = missing
                    ? $"O registro {row.Number}, campo «{table.Fields[index].Name}», não possui valor."
                    : $"O registro {row.Number}, campo «{table.Fields[index].Name}», contém «{text}». Configure uma substituição, use categorias (one-hot) ou selecione um campo numérico.";

                if (!(missing ? options.SkipMissingRows : options.SkipInvalidRows))
                    throw new FormatException(reason);

                issues.Add(new DatasetIssue(row.Number, reason));
                break;
            }

            if (cells.Count == selected.Length)
                prepared.Add(new PreparedRow(row.Number, cells));
        }

        if (prepared.Count == 0)
            throw new FormatException("Nenhuma amostra válida restou após o tratamento dos dados.");

        splitOptions ??= new DatasetSplitOptions(0, 0);
        var stratifyKey = splitOptions.StratifyFieldKey;

        if (stratifyKey is not null && (!selected.Contains(stratifyKey) ||
            rules.GetValueOrDefault(stratifyKey)?.Encoding != FieldEncoding.OneHot))
            throw new FormatException("Escolha um campo categórico usado pela rede para estratificar os dados.");

        var split = DatasetSplit.Create(
            prepared.Count,
            splitOptions,
            stratifyKey is null ? null : index => prepared[index].Cells[stratifyKey].Category!);

        var categories = new Dictionary<string, IReadOnlyList<string>>();

        foreach (var key in selected.Where(key => rules.GetValueOrDefault(key)?.Encoding == FieldEncoding.OneHot))
        {
            // Holdout records never define the vocabulary used by the network.
            var values = split.Training.Select(index => prepared[index].Cells[key].Category!)
                .Distinct().Order(StringComparer.Ordinal).ToArray();

            if (values.Length > 256)
                throw new FormatException($"O campo «{table.Fields[fieldIndices[key]].Name}» tem mais de 256 categorias. Revise a codificação.");

            categories[key] = Array.AsReadOnly(values);

            if (prepared.Any(row => !values.Contains(row.Cells[key].Category!, StringComparer.Ordinal)))
                throw new FormatException($"O campo «{table.Fields[fieldIndices[key]].Name}» contém categorias ausentes no treino. Ajuste a divisão ou use estratificação.");
        }

        var allMappings = inputMappings.Concat(targetMappings).ToArray();

        foreach (var mapping in allMappings)
        {
            var actual = mapping.Fields.Sum(key => categories.TryGetValue(key, out var values) ? values.Count : 1);
            var shape = network.GetShape(mapping.NodeId);
            var expected = shape.Aggregate(1L, (count, dimension) => count * dimension);

            if (actual != expected)
            {
                var node = network.Nodes.First(node => node.Id == mapping.NodeId);
                throw new FormatException($"«{node.Name}» exige {expected} elementos; os campos e codificações selecionados geram {actual}.");
            }
        }

        var perExample = allMappings.Sum(mapping => mapping.Fields.Sum(key => categories.TryGetValue(key, out var values) ? values.Count : 1));

        if ((long)perExample * prepared.Count > 1_000_000)
            throw new FormatException("Os tensores mapeados excedem um milhão de valores nesta importação.");

        var examples = new TrainingExample[prepared.Count];

        for (var index = 0; index < prepared.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            examples[index] = new TrainingExample(Convert(prepared[index], inputMappings), Convert(prepared[index], targetMappings));
        }

        var evaluationTasks = DescribeTasks(targetMappings, examples, categories, tasks);

        return new TrainingDataset(
            name,
            examples,
            issues.AsReadOnly(),
            new ReadOnlyDictionary<string, IReadOnlyList<string>>(categories),
            split,
            splitOptions,
            evaluationTasks);

        Dictionary<Guid, Tensor> Convert(PreparedRow row, IReadOnlyList<TensorMapping> mappings)
        {
            var result = new Dictionary<Guid, Tensor>();

            foreach (var mapping in mappings)
            {
                var values = new List<float>();

                foreach (var key in mapping.Fields)
                {
                    var cell = row.Cells[key];

                    if (categories.TryGetValue(key, out var labels))
                        values.AddRange(labels.Select(label => label == cell.Category ? 1f : 0f));
                    else
                        values.Add(cell.Number);
                }

                result[mapping.NodeId] = new Tensor([.. network.GetShape(mapping.NodeId)], [.. values]);
            }

            return result;
        }
    }

    private static IReadOnlyList<PredictionTask> DescribeTasks(
        IReadOnlyList<TensorMapping> mappings,
        IReadOnlyList<TrainingExample> examples,
        IReadOnlyDictionary<string, IReadOnlyList<string>> categories,
        IReadOnlyList<PredictionTask>? requested)
    {
        if (requested is not null && (requested.Select(task => task.OutputId).Distinct().Count() != requested.Count ||
            requested.Any(task => !Enum.IsDefined(task.Kind) || mappings.All(mapping => mapping.NodeId != task.OutputId))))
            throw new FormatException("Configure uma finalidade válida para cada saída, sem duplicações.");

        var result = new List<PredictionTask>();

        foreach (var mapping in mappings)
        {
            var labels = mapping.Fields.Count == 1 ? categories.GetValueOrDefault(mapping.Fields[0]) : null;
            var task = requested?.FirstOrDefault(item => item.OutputId == mapping.NodeId);
            var kind = task?.Kind ?? (labels is null ? PredictionKind.Regression : PredictionKind.Classification);
            var elements = examples[0].Targets[mapping.NodeId].Length;

            if (kind == PredictionKind.Classification)
            {
                var classes = elements == 1 ? 2 : elements;

                if (labels?.Count == 1 || classes > 256)
                    throw new FormatException("Classificação precisa de 2 a 256 categorias.");

                if (labels is null && task?.ClassLabels is { } supplied)
                {
                    if (supplied.Count != classes || supplied.Distinct(StringComparer.Ordinal).Count() != classes)
                        throw new FormatException("Os nomes das categorias devem ser distintos e corresponder às saídas da classificação.");

                    labels = Array.AsReadOnly(supplied.ToArray());
                }

                foreach (var example in examples)
                {
                    var values = example.Targets[mapping.NodeId].Data;
                    var total = 0;

                    foreach (var value in values)
                    {
                        if (value is not (0 or 1))
                            throw InvalidClassification();

                        total += (int)value;
                    }

                    if (values.Length > 1 && total != 1)
                        throw InvalidClassification();
                }

                labels ??= Array.AsReadOnly(Enumerable.Range(0, classes)
                    .Select(index => index.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray());
            }

            result.Add(new PredictionTask(mapping.NodeId, kind, labels, task?.Values ?? PredictionValues.Probabilities));
        }

        return result.AsReadOnly();
    }

    private static FormatException InvalidClassification()
        => new("Para classificação, use um alvo categórico (one-hot) ou um alvo binário com valores 0 e 1.");

    private static void ValidateNodes(IReadOnlyList<TensorMapping> mappings, IReadOnlyList<NetworkNode> nodes, string role)
    {
        if (mappings.Count != nodes.Count || mappings.Select(mapping => mapping.NodeId).Distinct().Count() != nodes.Count ||
            nodes.Any(node => mappings.All(mapping => mapping.NodeId != node.Id)))
            throw new FormatException($"Configure um mapeamento para cada tensor de {role} da rede aplicada.");

        if (mappings.Any(mapping => mapping.Fields.Count == 0 || mapping.Fields.Distinct().Count() != mapping.Fields.Count))
            throw new FormatException($"Escolha campos distintos e ordenados para cada tensor de {role}.");
    }

    private sealed record PreparedCell(float Number, string? Category);
    private sealed record PreparedRow(int Number, IReadOnlyDictionary<string, PreparedCell> Cells);
}
