using System.Collections.ObjectModel;

using LucidTensor.Core;
using LucidTensor.IO.Datasets;
using LucidTensor.UI.Training;

namespace LucidTensor.UI.Examples;

internal sealed class IrisExample
{
    public const string DataUrl = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv";
    public const float LearningRate = .001f;
    public const int Epochs = 100;
    public static OptimizerConfiguration Optimizer { get; } = new(OptimizerAlgorithm.Adam);

    public NetworkGraph Graph { get; }
    public Network Network { get; }
    public TrainingDataset Dataset { get; }
    public IReadOnlyList<TensorMapping> Inputs { get; }
    public IReadOnlyList<TensorMapping> Targets { get; }
    public IReadOnlyDictionary<Guid, LossOptions> Losses { get; }

    public IrisExample(DatasetTable table, CancellationToken cancellationToken)
    {
        var features = new[] { "sepal_length", "sepal_width", "petal_length", "petal_width" }
            .Select(name => FindField(table, name).Key).ToArray();
        var species = FindField(table, "species").Key;
        var random = new Random(42);
        Graph = new NetworkGraph();
        var input = Graph.AddInput("Medidas da flor", 1, 4);
        var hiddenWeights = Graph.AddParameter("Pesos ocultos", TensorInitialization.XavierUniform(4, 8, random));
        var hiddenBias = Graph.AddParameter("Viés oculto", new Tensor([1, 8], new float[8]));
        var projection = Graph.AddOperation("Projeção oculta", NetworkOperation.MatMul, input, hiddenWeights);
        var hiddenSum = Graph.AddOperation("Soma oculta", NetworkOperation.Add, projection, hiddenBias);
        var activation = Graph.AddOperation("Ativação Tanh", NetworkOperation.Tanh, hiddenSum);
        var outputWeights = Graph.AddParameter("Pesos de saída", TensorInitialization.XavierUniform(8, 3, random));
        var outputBias = Graph.AddParameter("Viés de saída", new Tensor([1, 3], new float[3]));
        var outputProjection = Graph.AddOperation("Projeção de saída", NetworkOperation.MatMul, activation, outputWeights);
        var output = Graph.AddOperation("Espécie prevista", NetworkOperation.Add, outputProjection, outputBias);
        Graph.SetOutput(output);
        Network = Graph.Build();

        Inputs = [new TensorMapping(input.Id, features)];
        Targets = [new TensorMapping(output.Id, [species])];
        Losses = new ReadOnlyDictionary<Guid, LossOptions>(new Dictionary<Guid, LossOptions>
        {
            [output.Id] = new(LossKind.CrossEntropyWithLogits)
        });

        Dataset = DatasetMapper.Map("Iris", table, Inputs, Targets, Network,
            transforms: [new FieldTransform(species, FieldEncoding.OneHot)],
            cancellationToken: cancellationToken,
            splitOptions: new DatasetSplitOptions(StratifyFieldKey: species),
            tasks: [new PredictionTask(output.Id, PredictionKind.Classification, Values: PredictionValues.Logits)]);
    }

    private static DatasetField FindField(DatasetTable table, string name)
        => table.Fields.FirstOrDefault(field => field.Name == name)
            ?? throw new FormatException($"O exemplo Iris precisa do campo ‘{name}’. Confira a fonte dos dados.");
}
