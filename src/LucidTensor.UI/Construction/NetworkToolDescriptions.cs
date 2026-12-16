using LucidTensor.Core;

namespace LucidTensor.UI.Construction;

public sealed record OperationTool(NetworkOperation Operation, string Name, string Description)
{
    public int InputCount => NetworkOperations.GetInputCount(Operation);
}

public sealed record TensorRole(NetworkNodeKind Kind, string Name);
public sealed record TensorInitializer(
    string Name,
    bool NeedsValues,
    string Description,
    string ValuesLabel,
    Func<int[], float[], float[]> Create);
