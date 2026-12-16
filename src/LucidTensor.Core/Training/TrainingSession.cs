using System.Collections.ObjectModel;

using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

/// <summary>Trains a network, runs inference, and keeps a history with optional snapshots of training steps.</summary>
public sealed class TrainingSession
{
    private readonly List<TrainingStep> _history = [];
    private readonly Dictionary<int, TrainingSnapshot> _snapshots = [];
    private int _step;
    private int _epoch;

    /// <summary>The network evaluated and updated by this session.</summary>
    public Network Network { get; }

    /// <summary>The optimizer used for subsequent training steps.</summary>
    public IOptimizer Optimizer { get; set; }

    /// <summary>The loss function, called with the prediction and target in that order.</summary>
    /// <remarks>Must return a finite rank-zero tensor connected to the prediction for differentiation.</remarks>
    public Func<Tensor, Tensor, Tensor> Loss { get; set; }

    /// <summary>Per-output losses. Outputs absent from this map use <see cref="Loss"/>.</summary>
    public IReadOnlyDictionary<Guid, LossOptions> OutputLosses { get; private set; } =
        new ReadOnlyDictionary<Guid, LossOptions>(new Dictionary<Guid, LossOptions>());

    /// <summary>Replaces output-specific losses after validating output identifiers and option values.</summary>
    /// <remarks>Configuration is copied. Existing captures and parameters remain unchanged.</remarks>
    public void SetOutputLosses(IReadOnlyDictionary<Guid, LossOptions> losses)
    {
        ArgumentNullException.ThrowIfNull(losses);
        var copied = new Dictionary<Guid, LossOptions>();

        foreach (var (id, options) in losses)
        {
            ArgumentNullException.ThrowIfNull(options);

            if (!Network.Outputs.Any(output => output.Id == id))
                throw new ArgumentException("Loss configuration must identify a network output.", nameof(losses));

            if (!Enum.IsDefined(options.Kind) || !float.IsFinite(options.Delta) || options.Delta <= 0)
                throw new ArgumentException("Loss options must be valid and Huber delta must be positive.", nameof(losses));

            if (options.Kind == LossKind.CrossEntropyWithLogits)
            {
                var shape = Network.GetShape(id);
                var axis = Tensor.NormalizeAxis(shape, options.Axis);

                if (shape[axis] < 2)
                    throw new ArgumentException("Multiclass loss requires at least two classes.", nameof(losses));
            }

            copied.Add(id, options);
        }

        OutputLosses = new ReadOnlyDictionary<Guid, LossOptions>(copied);
    }

    /// <summary>The completed training steps in execution order, including steps taken without snapshots.</summary>
    public IReadOnlyList<TrainingStep> History => _history.AsReadOnly();

    /// <summary>The captured training snapshots, keyed by <see cref="TrainingStep.Number"/>.</summary>
    /// <remarks>Steps executed without capture have no entry. The collection reflects subsequent training and calls to <see cref="ClearHistory"/>.</remarks>
    public IReadOnlyDictionary<int, TrainingSnapshot> Snapshots { get; }

    /// <summary>Creates a session using the supplied network and optimizer.</summary>
    /// <param name="network">The network to train or evaluate.</param>
    /// <param name="optimizer">The optimizer used to update its parameters.</param>
    /// <param name="loss">The prediction-and-target loss function, or null to use mean squared error.</param>
    public TrainingSession(
        Network network,
        IOptimizer optimizer,
        Func<Tensor, Tensor, Tensor>? loss = null)
    {
        ArgumentNullException.ThrowIfNull(network);
        ArgumentNullException.ThrowIfNull(optimizer);

        Network = network;
        Optimizer = optimizer;
        Loss = loss ?? LossFunctions.MeanSquaredError;
        Snapshots = new ReadOnlyDictionary<int, TrainingSnapshot>(_snapshots);
    }

    /// <summary>Evaluates the current network without recording gradients or adding to the training history.</summary>
    /// <param name="input">A tensor whose shape exactly matches <see cref="Network.InputShape"/>.</param>
    /// <returns>An independent copy of the output values with gradient tracking disabled.</returns>
    public Tensor Predict(Tensor input)
    {
        using var noGrad = Autograd.NoGrad();

        return Network.Forward(input).Detach();
    }

    /// <summary>Evaluates all outputs from node-bound inputs and returns independent output tensors.</summary>
    public IReadOnlyDictionary<Guid, Tensor> Predict(IReadOnlyDictionary<Guid, Tensor> inputs)
    {
        using var noGrad = Autograd.NoGrad();

        return new ReadOnlyDictionary<Guid, Tensor>(Network.Forward(inputs)
            .ToDictionary(pair => pair.Key, pair => pair.Value.Detach()));
    }

    /// <summary>Computes output values and losses without gradients, parameter updates, snapshots, or history changes.</summary>
    public PredictionEvaluation Evaluate(TrainingExample example)
    {
        ArgumentNullException.ThrowIfNull(example);
        using var noGrad = Autograd.NoGrad();
        var targets = example.BindTargets(Network);
        Network.ValidateBindings(targets, Network.Outputs, "Target");
        var predictions = Predict(example.BindInputs(Network));
        var losses = new Dictionary<Guid, float>();

        foreach (var output in Network.Outputs)
            losses[output.Id] = ComputeLoss(output.Id, predictions[output.Id], targets[output.Id]).Item();

        var result = new PredictionEvaluation(predictions, new ReadOnlyDictionary<Guid, float>(losses));

        if (!float.IsFinite(result.TotalLoss))
            throw new InvalidOperationException("Total evaluation loss must be finite.");

        return result;
    }

    private Tensor ComputeLoss(Guid outputId, Tensor prediction, Tensor target)
    {
        var loss = OutputLosses.TryGetValue(outputId, out var configured)
            ? configured.Evaluate(prediction, target)
            : Loss(prediction, target);

        if (loss.Rank != 0 || !float.IsFinite(loss.Item()))
            throw new InvalidOperationException("Loss must return a finite scalar for every output.");

        return loss;
    }

    /// <summary>Runs a forward pass, computes gradients, updates parameters, and records the resulting training step.</summary>
    /// <param name="example">An input and target matching the network's input and output shapes.</param>
    /// <param name="captureSnapshot">Whether to capture the forward and backward calculations and parameter updates.</param>
    /// <remarks>For multiple outputs, sums the loss computed for each output. Clears parameter gradients before the step. The supplied input and target tensors are not modified.</remarks>
    /// <exception cref="InvalidOperationException">Autograd recording is disabled, the network has no parameters, or the loss is not a finite rank-zero tensor.</exception>
    public TrainingStep TrainStep(TrainingExample example, bool captureSnapshot = false)
        => TrainStep(example, captureSnapshot, null);

    /// <summary>Runs one training step per supplied example or batch, assigning the same epoch number to those steps.</summary>
    /// <param name="examples">A nonempty sequence of inputs and targets matching the network's fixed shapes.</param>
    /// <param name="captureSnapshots">Whether to capture each step in this epoch.</param>
    /// <param name="cancellationToken">Stops before the next step; completed parameter updates and history are preserved.</param>
    /// <returns>The completed steps for this epoch in execution order.</returns>
    /// <remarks>Each item causes a parameter update. A batch must be represented by tensors whose shapes the network accepts.</remarks>
    public IReadOnlyList<TrainingStep> TrainEpoch(
        IEnumerable<TrainingExample> examples,
        bool captureSnapshots = false,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(examples);
        cancellationToken.ThrowIfCancellationRequested();
        using var iterator = examples.GetEnumerator();

        if (!iterator.MoveNext())
            throw new ArgumentException("An epoch needs at least one example or batch.", nameof(examples));

        var epoch = ++_epoch;
        var steps = new List<TrainingStep>();

        do
        {
            cancellationToken.ThrowIfCancellationRequested();
            steps.Add(TrainStep(iterator.Current, captureSnapshots, epoch));
        } while (iterator.MoveNext());

        return steps.AsReadOnly();
    }

    /// <summary>Clears the recorded training history and snapshots, preserving parameters and step and epoch numbering.</summary>
    public void ClearHistory()
    {
        _history.Clear();
        _snapshots.Clear();
    }

    private TrainingStep TrainStep(TrainingExample example, bool captureSnapshot, int? epoch)
    {
        ArgumentNullException.ThrowIfNull(example);

        if (!Autograd.IsRecording)
            throw new InvalidOperationException("Training requires autograd recording.");

        var suppliedInputs = example.BindInputs(Network);
        var targets = example.BindTargets(Network);
        Network.ValidateBindings(suppliedInputs, Network.Inputs, "Input");
        Network.ValidateBindings(targets, Network.Outputs, "Target");
        var parameters = Network.Parameters();

        if (parameters.Count == 0)
            throw new InvalidOperationException("Training requires at least one parameter.");

        foreach (var parameter in parameters)
            parameter.ZeroGrad();

        var inputs = suppliedInputs.ToDictionary(pair => pair.Key, pair => pair.Value.Detach().RequireGradient());
        using var capture = captureSnapshot ? new SnapshotBuilder() : null;
        var sources = captureSnapshot ? new Dictionary<Tensor, Guid>() : null;
        var predictions = Network.Execute(inputs, sources);
        Tensor? error = null;

        foreach (var output in Network.Outputs)
        {
            var target = targets[output.Id].Detach();
            SnapshotBuilder.SetTarget(target, output.Id);
            var component = ComputeLoss(output.Id, predictions[output.Id], target);
            error = error is null ? component : error + component;
        }

        if (error is null || error.Rank != 0 || !float.IsFinite(error.Item()))
            throw new InvalidOperationException("Loss must return a finite scalar.");

        var value = error.Item();
        TensorSnapshot? photo = null;

        if (captureSnapshot)
            photo = error.BackwardWithSnapshot(sourceNodes: sources);
        else
            error.Backward();

        // O backward já copiou os pesos e gradientes. Depois de Step copiamos apenas
        // os novos pesos, sem duplicar novamente todo o grafo de cálculo.
        var before = photo is { } capturedPhoto
            ? TrainingSnapshot.Traverse(capturedPhoto)
                .Where(tensor => tensor.SourceNodeId.HasValue)
                .ToDictionary(tensor => tensor.SourceNodeId!.Value)
            : null;

        var optimizerName = captureSnapshot ? Optimizer.Name : "";
        var learningRate = captureSnapshot ? Optimizer.LearningRate : 0;
        IReadOnlyList<OptimizerStepDetails?> optimizerDetails = [];

        if (captureSnapshot)
            optimizerDetails = Optimizer.StepWithSnapshot(parameters);
        else
            Optimizer.Step(parameters);

        TrainingSnapshot? snapshot = null;

        if (photo is not null)
        {
            var parameterIndices = parameters.Select((parameter, index) => (parameter, index))
                .ToDictionary(pair => pair.parameter, pair => pair.index);
            var updates = Network.Nodes
                .Where(node => node.Kind == NetworkNodeKind.Parameter)
                .Select(node =>
                    new ParameterUpdate(
                        node.Id,
                        before![node.Id],
                        before[node.Id].Grad!,
                        Network.GetParameter(node.Id)
                            .Detach()
                            .Snapshot(),
                        optimizerDetails.ElementAtOrDefault(parameterIndices[Network.GetParameter(node.Id)])
                    )
                )
                .ToArray();

            snapshot = new TrainingSnapshot(
                Network,
                photo,
                updates,
                optimizerName,
                learningRate
            );
        }

        var step = new TrainingStep(++_step,
            epoch,
            value,
            snapshot);
        _history.Add(step);

        if (snapshot is not null)
            _snapshots.Add(step.Number,
                snapshot);

        return step;
    }
}
