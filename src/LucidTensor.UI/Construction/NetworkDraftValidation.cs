using LucidTensor.Core;
using LucidTensor.UI.Models;

namespace LucidTensor.UI.Construction;

internal static class NetworkDraftValidation
{
    public static ConfigurationIssue Describe(InvalidOperationException exception)
    {
        if (exception is not NetworkValidationException validation)
            return new("Não foi possível validar a rede. Confira as conexões e os formatos dos tensores.");

        return validation.Error switch
        {
            NetworkValidationError.MissingOutput => new("Selecione um nó da rede e use ‘Adicionar às saídas’."),
            NetworkValidationError.DisconnectedNode => new("Há nós sem caminho até uma saída. Conecte-os ou remova os que não serão usados."),
            NetworkValidationError.Cycle => new("As conexões formam um ciclo. A rede deve seguir até uma saída sem retornar a um nó anterior."),
            NetworkValidationError.MissingInput => new("Adicione pelo menos um tensor de entrada à rede."),
            NetworkValidationError.InvalidOptions => new($"{OperationName(validation)}: confira a dimensão das classes e a inclinação para valores negativos."),
            NetworkValidationError.IncompatibleShapes => DescribeShapes(validation),
            NetworkValidationError.InvalidInputCount => new($"{OperationName(validation)}: selecione {validation.RequiredInputs} entrada(s) para a operação."),
            _ => new("Confira as conexões e os formatos dos tensores.")
        };
    }

    private static ConfigurationIssue DescribeShapes(NetworkValidationException validation)
    {
        var shapes = validation.Shapes.Select(shape => shape.Count == 0 ? "escalar" : string.Join(" × ", shape));

        return new($"{OperationName(validation)}: formatos {string.Join(" e ", shapes)} incompatíveis. Ajuste os tensores conectados.");
    }

    private static string OperationName(NetworkValidationException validation)
        => NetworkTools.Operations.FirstOrDefault(tool => tool.Operation == validation.Operation)?.Name ?? "Operação";
}
