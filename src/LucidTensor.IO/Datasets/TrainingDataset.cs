using LucidTensor.Core;

namespace LucidTensor.IO.Datasets;

/// <summary>Node-bound numeric examples and the import issues excluded by the chosen policies.</summary>
public sealed class TrainingDataset
{
    public string Name { get; }
    public IReadOnlyList<TrainingExample> Examples { get; }
    public IReadOnlyList<DatasetIssue> Issues { get; }
    public IReadOnlyDictionary<string, IReadOnlyList<string>> Categories { get; }
    public IReadOnlyList<TrainingExample> Training { get; }
    public IReadOnlyList<TrainingExample> Validation { get; }
    public IReadOnlyList<TrainingExample> Test { get; }
    public DatasetSplitOptions SplitOptions { get; }
    public IReadOnlyList<PredictionTask> Tasks { get; }

    internal TrainingDataset(
        string name,
        TrainingExample[] examples,
        IReadOnlyList<DatasetIssue> issues,
        IReadOnlyDictionary<string, IReadOnlyList<string>> categories,
        DatasetSplit split,
        DatasetSplitOptions splitOptions,
        IReadOnlyList<PredictionTask> tasks)
    {
        Name = name;
        Examples = Array.AsReadOnly(examples);
        Issues = issues;
        Categories = categories;
        Training = Array.AsReadOnly(split.Training.Select(index => examples[index]).ToArray());
        Validation = Array.AsReadOnly(split.Validation.Select(index => examples[index]).ToArray());
        Test = Array.AsReadOnly(split.Test.Select(index => examples[index]).ToArray());
        SplitOptions = splitOptions;
        Tasks = tasks;
    }

    /// <summary>Compares tensor values, shapes, bindings, and membership in each partition.</summary>
    public bool HasSameExamplesAndSplit(TrainingDataset other)
    {
        ArgumentNullException.ThrowIfNull(other);

        return SameExamples(Training, other.Training) &&
            SameExamples(Validation, other.Validation) &&
            SameExamples(Test, other.Test);

        static bool SameExamples(IReadOnlyList<TrainingExample> left, IReadOnlyList<TrainingExample> right)
        {
            if (left.Count != right.Count)
                return false;

            for (var index = 0; index < left.Count; index++)
                if (!SameTensors(left[index].Inputs, right[index].Inputs) || !SameTensors(left[index].Targets, right[index].Targets))
                    return false;

            return true;
        }

        static bool SameTensors(IReadOnlyDictionary<Guid, Tensor> left, IReadOnlyDictionary<Guid, Tensor> right)
            => left.Count == right.Count && left.All(pair => right.TryGetValue(pair.Key, out var tensor) &&
                pair.Value.Shape.SequenceEqual(tensor.Shape) && pair.Value.Data.SequenceEqual(tensor.Data));
    }

    /// <summary>Returns whether every binding matches the current network's node IDs and exact dimensions.</summary>
    public bool IsCompatibleWith(Network network)
    {
        if (Examples.Count == 0)
            return false;

        var first = Examples[0];

        return Matches(first.Inputs, network.Inputs) && Matches(first.Targets, network.Outputs);

        bool Matches(IReadOnlyDictionary<Guid, Tensor> tensors, IReadOnlyList<NetworkNode> nodes)
            => tensors.Count == nodes.Count && nodes.All(node => tensors.TryGetValue(node.Id, out var tensor) &&
                tensor.HasShape(network.GetShape(node.Id)));
    }
}
