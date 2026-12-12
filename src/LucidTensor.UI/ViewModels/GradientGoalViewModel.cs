using CommunityToolkit.Mvvm.ComponentModel;

namespace LucidTensor.UI.ViewModels;

public partial class GradientGoalViewModel(
    TensorViewModel parameter,
    IReadOnlySet<TensorViewModel> requiredOutputs,
    string chainLatex,
    IReadOnlyDictionary<TensorViewModel, string> highlightedChains) : ObservableObject
{
    public TensorViewModel Parameter { get; } = parameter;
    public string Name => Parameter.Name;
    public string ChainLatex { get; } = chainLatex;

    [ObservableProperty]
    public partial string ActiveChainLatex { get; private set; } = chainLatex;

    [ObservableProperty]
    public partial string PositionText { get; private set; } = "Aguardando a retropropagação.";

    public void Focus(TensorViewModel? output)
    {
        ActiveChainLatex = output is not null && highlightedChains.TryGetValue(output, out var chain)
            ? chain
            : ChainLatex;
        PositionText = output is null ? "Partimos do erro para encontrar o gradiente do parâmetro."
            : requiredOutputs.Contains(output) ? $"Derivando {output.Name}. O fator em foco está entre colchetes na cadeia."
            : $"A operação {output.Name} está em outro ramo da rede.";
    }
}
