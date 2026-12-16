namespace LucidTensor.UI.Playback.Operations;

// Register before building a playback. The same definitions are used by the graph and its explanations.
public sealed class OperationCatalog
{
    private readonly Dictionary<string, OperationPresentation> _operations = [];
    private readonly Dictionary<string, OptimizerPresentation> _optimizers = [];
    private readonly OperationPresentation _parameterUpdate =
        new("ParameterUpdate", "Atualização do parâmetro", "Resultado auxiliar", "←");

    public OperationCatalog()
    {
        ActivationAndLossCatalog.Register(this);
        Register(new AddPresentation());
        Register(new SubtractPresentation());
        Register(new MultiplyElementsPresentation());
        Register(new DividePresentation());
        Register(new DivideGradientPresentation());
        Register(new MatMulPresentation());
        Register(new DotPresentation());
        Register(new SumPresentation());
        Register(new MeanPresentation());
        Register(new TransposePresentation());
        Register(new ValueTransferPresentation("Seed", "Gradiente inicial", "Gradiente inicial", "1"));
        Register(new ValueTransferPresentation("Broadcast", "Expansão do gradiente", "Gradiente expandido", "↗", "b"));
        Register(new ValueTransferPresentation("ChainRule", "Distribuição do gradiente", "Resultado auxiliar", "↦"));
        Register(_parameterUpdate);
        Register(new OptimizerPresentation("Sgd", "SGD", new SgdUpdatePresentation()));
        Register(new OptimizerPresentation("SgdMomentum", "SGD com momentum",
            new AdaptiveUpdatePresentation("MomentumUpdate", "Atualização por momentum", false)));
        Register(new OptimizerPresentation("Adam", "Adam",
            new AdaptiveUpdatePresentation("AdamUpdate", "Atualização por Adam", true)));
    }

    public void Register(OperationPresentation operation)
    {
        ArgumentNullException.ThrowIfNull(operation);
        ArgumentException.ThrowIfNullOrWhiteSpace(operation.Name);
        _operations[operation.Name] = operation;
    }

    public void Register(OptimizerPresentation optimizer)
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        ArgumentException.ThrowIfNullOrWhiteSpace(optimizer.Name);
        Register(optimizer.Update);
        _optimizers[optimizer.Name] = optimizer;
    }

    public OperationPresentation this[string name] => _operations.TryGetValue(name, out var operation)
        ? operation
        : new OperationPresentation(name, name, "Resultado auxiliar", "ƒ");

    public OptimizerPresentation Optimizer(string name) => _optimizers.TryGetValue(name, out var optimizer)
        ? optimizer
        : new OptimizerPresentation(name, name, _parameterUpdate);
}
