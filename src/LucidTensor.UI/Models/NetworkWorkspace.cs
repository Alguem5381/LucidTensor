using CommunityToolkit.Mvvm.ComponentModel;

using LucidTensor.Core;
using LucidTensor.IO.Datasets;
using LucidTensor.UI.Training;

namespace LucidTensor.UI.Models;

// Navigation must keep the same network instance and its trained parameters.
public partial class NetworkWorkspace : ObservableObject
{
    private int _nextExample;
    private int _lastEpoch;
    private readonly List<EpochEvaluation> _evaluations = [];
    private Random _trainingOrder = new(42);
    private OptimizerConfiguration _appliedOptimizer = new();
    public IReadOnlyList<EpochEvaluation> Evaluations => _evaluations.AsReadOnly();

    [ObservableProperty]
    public partial EpochEvaluation? LatestEvaluation { get; private set; }

    [ObservableProperty]
    public partial EvaluationReport? TestEvaluation { get; private set; }

    [ObservableProperty]
    public partial bool IsEvaluating { get; private set; }

    public NetworkGraph Graph { get; private set; }
    public TrainingSession Session { get; private set; }
    public OptimizerSettingsViewModel OptimizerSettings { get; } = new();
    public string OptimizerDescription => TrainingChoices.Optimizers.First(choice => choice.Algorithm == _appliedOptimizer.Algorithm).Name;
    public int GraphRevision => Graph.Version;
    public void NotifyGraphEdited() => OnPropertyChanged(nameof(GraphRevision));
    public Network Network => Session.Network;
    public bool HasTrainableParameters => Network.Nodes.Any(node => node.Kind == NetworkNodeKind.Parameter);

    [ObservableProperty]
    public partial TrainingDataset? Dataset { get; private set; }

    public bool HasExamples => Dataset?.IsCompatibleWith(Network) == true;
    public bool CanTrain => HasExamples && HasTrainableParameters;
    public bool IsComputing { get; private set; }
    public string DataCompatibilityMessage => Dataset is { } dataset
        ? dataset.IsCompatibleWith(Network)
            ? $"{dataset.Training.Count} treino · {dataset.Validation.Count} validação · {dataset.Test.Count} teste"
            : "Os dados não correspondem aos formatos da rede aplicada. Revise os dados na construção da rede."
        : "Importe e configure os dados na construção da rede antes de treinar.";


    public float LearningRate
    {
        get => Session.Optimizer.LearningRate;
        set
        {
            if (Session.Optimizer.LearningRate == value)
                return;

            Session.Optimizer.LearningRate = value;
            OnPropertyChanged();
        }
    }

    public int ParameterVersion { get; private set; }
    public int CurrentEpoch => LastStep?.Epoch ?? _lastEpoch;

    [ObservableProperty]
    public partial bool IsTraining { get; set; }

    [ObservableProperty]
    public partial bool IsPlaybackActive { get; set; }

    [ObservableProperty]
    public partial float? MeanLoss { get; private set; }

    [ObservableProperty, NotifyPropertyChangedFor(nameof(CurrentEpoch))]
    public partial TrainingStep? LastStep { get; private set; }

    public NetworkWorkspace()
    {
        var graph = new NetworkGraph();
        var input = graph.AddInput("Entrada");
        var scale = graph.AddConstant("Escala da entrada", new Tensor([1, 2], [.1f, .2f]));
        var hiddenWeights = graph.AddParameter("Pesos ocultos", new Tensor([2, 2], [.5f, -.2f, .3f, .4f]));
        var bias = graph.AddParameter("Viés", Tensor.Scalar(.1f));
        var outputWeights = graph.AddParameter("Pesos de saída", new Tensor([2, 1], [.6f, -.3f]));
        var features = graph.AddOperation("Características", NetworkOperation.MultiplyElements, input, scale);
        var projection = graph.AddOperation("Projeção", NetworkOperation.MatMul, features, hiddenWeights);
        var sum = graph.AddOperation("Soma com viés", NetworkOperation.Add, projection, bias);
        var activation = graph.AddOperation("Ativação quadrática", NetworkOperation.Square, sum);
        var output = graph.AddOperation("Saída matricial", NetworkOperation.MatMul, activation, outputWeights);
        var prediction = graph.AddOperation("Previsão", NetworkOperation.Sum, output);

        graph.SetOutput(prediction);
        Graph = graph;
        Session = new TrainingSession(graph.Build(), new Sgd(.001f));
    }

    public void StartNewGraph() => ReplaceDraft(new NetworkGraph());

    public void ReplaceDraft(NetworkGraph graph)
    {
        Graph = graph;
        OnPropertyChanged(nameof(Graph));
    }

    public void ApplyNetworkAndData(Network network, TrainingDataset dataset, float learningRate,
        IReadOnlyDictionary<Guid, LossOptions>? outputLosses = null)
    {
        if (IsTraining || IsEvaluating)
            throw new InvalidOperationException("Stop training before replacing the network or dataset.");

        if (network.GraphId != Graph.Id || network.Version != Graph.Version || !dataset.IsCompatibleWith(network))
            throw new InvalidOperationException("The draft changed during validation. Apply again.");

        // New holdout assignments must not inherit parameters trained on their records.
        if (ReferenceEquals(network, Network) && Dataset?.HasSameExamplesAndSplit(dataset) != true)
            network = Graph.Build();

        var configuration = OptimizerSettings.Read();
        var optimizer = ReferenceEquals(network, Network) && configuration == _appliedOptimizer
            ? Session.Optimizer
            : configuration.Create(learningRate);
        var session = new TrainingSession(network, optimizer, Session.Loss);
        session.SetOutputLosses(outputLosses ?? new Dictionary<Guid, LossOptions>());
        optimizer.LearningRate = learningRate;
        Dataset = dataset;
        _appliedOptimizer = configuration;
        SetSession(session);
    }

    public IReadOnlyList<TrainingExample> GetTrainingExamples()
    {
        if (!HasExamples)
            throw new InvalidOperationException(DataCompatibilityMessage);

        return Dataset!.Training;
    }

    private void SetSession(TrainingSession session)
    {
        Session = session;
        _nextExample = _lastEpoch = 0;
        _evaluations.Clear();
        TestEvaluation = null;
        LatestEvaluation = null;
        _trainingOrder = new Random(Dataset?.SplitOptions.Seed ?? 42);
        OnPropertyChanged(nameof(Evaluations));
        MeanLoss = null;
        LastStep = null;

        foreach (var property in new[]
                 {
                     nameof(Session), nameof(LearningRate), nameof(Network), nameof(OptimizerDescription),
                     nameof(HasTrainableParameters), nameof(CurrentEpoch)
                 })
            OnPropertyChanged(property);

        NotifyDataChanged();
        ParameterVersion++;
        OnPropertyChanged(nameof(ParameterVersion));
    }

    private void NotifyDataChanged()
    {
        OnPropertyChanged(nameof(HasExamples));
        OnPropertyChanged(nameof(CanTrain));
        OnPropertyChanged(nameof(DataCompatibilityMessage));
    }

    public async Task TrainEpochAsync(
        IReadOnlyList<TrainingExample> examples,
        bool captureSnapshots,
        CancellationToken cancellationToken = default)
    {
        var session = Session;
        var previousCount = session.History.Count;
        var evaluated = false;
        TestEvaluation = null;
        IsComputing = true;

        try
        {
            var dataset = Dataset!;
            var report = await Task.Run(() =>
            {
                var shuffled = examples.ToArray();
                _trainingOrder.Shuffle(shuffled);
                var steps = session.TrainEpoch(shuffled, captureSnapshots, cancellationToken);
                var training = NetworkEvaluator.Evaluate(session, dataset.Training, dataset.Tasks, cancellationToken);
                var validation = dataset.Validation.Count == 0 ? null
                    : NetworkEvaluator.Evaluate(session, dataset.Validation, dataset.Tasks, cancellationToken);

                return new EpochEvaluation(steps[^1].Epoch!.Value, training, validation);
            }, cancellationToken);
            LatestEvaluation = report;
            evaluated = true;
            _evaluations.Add(report with { Training = report.Training.WithoutDetails(), Validation = report.Validation?.WithoutDetails() });
            OnPropertyChanged(nameof(Evaluations));
        }
        finally
        {
            IsComputing = false;
            // Publish on the UI thread, including steps completed before cancellation or a later failure.
            var history = session.History;
            var completed = new TrainingStep[history.Count - previousCount];

            for (var index = 0; index < completed.Length; index++)
                completed[index] = history[previousCount + index];

            if (completed.Length > 0)
            {
                if (!evaluated)
                    LatestEvaluation = null;

                MeanLoss = (float)completed.Average(step => (double)step.Loss);
                _lastEpoch = completed[^1].Epoch ?? _lastEpoch;
                _nextExample = completed.Length % examples.Count;
                LastStep = completed[^1];
            }

            ParameterVersion++;
            OnPropertyChanged(nameof(ParameterVersion));
        }
    }

    public void TrainNextStep()
    {
        if (IsTraining || IsComputing || !CanTrain)
            return;

        IsTraining = true;
        TestEvaluation = null;
        LatestEvaluation = null;

        try
        {
            var examples = GetTrainingExamples();
            var step = Session.TrainStep(examples[_nextExample % examples.Count], true);
            _nextExample = (_nextExample + 1) % examples.Count;
            MeanLoss = step.Loss;
            LastStep = step;
        }
        finally
        {
            IsTraining = false;
            ParameterVersion++;
            OnPropertyChanged(nameof(ParameterVersion));
        }
    }

    public async Task EvaluateTestAsync(CancellationToken cancellationToken = default)
    {
        if (IsTraining || IsEvaluating || Dataset is not { Test.Count: > 0 } dataset)
            return;

        IsEvaluating = IsComputing = true;

        try
        {
            TestEvaluation = await Task.Run(() =>
                NetworkEvaluator.Evaluate(Session, dataset.Test, dataset.Tasks, cancellationToken), cancellationToken);
        }
        finally
        {
            IsComputing = IsEvaluating = false;
        }
    }
}
