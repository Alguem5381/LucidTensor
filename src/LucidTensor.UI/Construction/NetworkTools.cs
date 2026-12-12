using LucidTensor.Core;

namespace LucidTensor.UI.Construction;

// Network tools include composed functions such as Mean; playback describes the primitive calculations they capture.
internal static class NetworkTools
{
    public static TensorInitializer RepeatValue { get; } = new(
        "Repetir um número",
        true,
        "Preenche todas as células com o mesmo número.",
        "Número a repetir",
        (shape, values) => values.Length == 1
            ? Enumerable.Repeat(values[0], Count(shape)).ToArray()
            : throw new ArgumentException("Informe apenas um valor para preencher o tensor.")
    );

    public static TensorInitializer ElementValues { get; } = new(
        "Informar cada elemento",
        true,
        "Informe um número por célula, em ordem de linhas. Uma matriz 2 × 2 exige quatro números.",
        "Valores · separados por espaço",
        (shape, values) => values.Length == Count(shape)
            ? values
            : throw new ArgumentException($"O formato exige {Count(shape)} valores, mas foram informados {values.Length}.")
    );

    public static IReadOnlyList<OperationTool> Operations { get; } =
    [
        new(NetworkOperation.Add, "Soma", "Soma os elementos de duas entradas."),
        new(NetworkOperation.Subtract, "Subtração", "Subtrai a segunda entrada da primeira."),
        new(NetworkOperation.MultiplyElements, "Produto elemento a elemento", "Multiplica os elementos correspondentes."),
        new(NetworkOperation.Divide, "Divisão", "Divide a primeira entrada pela segunda."),
        new(NetworkOperation.MatMul, "Multiplicação matricial", "Combina [m, n] com [n, p]. Também aceita multiplicação por escalar."),
        new(NetworkOperation.Relu, "ReLU", "Mantém valores positivos e zera os negativos. Em zero, usa derivada zero."),
        new(NetworkOperation.LeakyRelu, "Leaky ReLU", "Mantém uma inclinação configurável nos valores negativos."),
        new(NetworkOperation.Sigmoid, "Sigmoid", "Transforma cada valor em um número entre 0 e 1."),
        new(NetworkOperation.Tanh, "Tanh", "Transforma cada valor em um número entre −1 e 1."),
        new(NetworkOperation.Softmax, "Softmax", "Produz probabilidades que somam 1 na dimensão das classes."),
        new(NetworkOperation.Square, "Quadrado", "Eleva cada elemento ao quadrado. Pode compor uma ativação."),
        new(NetworkOperation.Transpose, "Transposição", "Troca as linhas e colunas de uma matriz."),
        new(NetworkOperation.Dot, "Produto escalar", "Combina dois vetores do mesmo tamanho em um escalar."),
        new(NetworkOperation.Sum, "Soma dos elementos", "Reduz os elementos a um escalar."),
        new(NetworkOperation.Mean, "Média", "Calcula a média dos elementos e retorna um escalar.")
    ];

    public static IReadOnlyList<TensorRole> Roles { get; } =
    [
        new(NetworkNodeKind.Parameter, "Parâmetro treinável"),
        new(NetworkNodeKind.Constant, "Constante"),
        new(NetworkNodeKind.Input, "Entrada da rede")
    ];

    public static IReadOnlyList<TensorInitializer> Initializers { get; } =
    [
        new("Zeros", false, "Inicia todas as células com 0.", "", (shape, _) => new float[Count(shape)]),
        new("Uns", false, "Inicia todas as células com 1.", "", (shape, _) => Enumerable.Repeat(1f, Count(shape)).ToArray()),
        new(
            "Aleatório entre −0,5 e 0,5",
            false,
            "Sorteia um valor independente para cada célula.",
            "",
            (shape, _) => Enumerable.Range(0, Count(shape)).Select(_ => Random.Shared.NextSingle() - .5f).ToArray()),
        new("Xavier uniforme", false, "Pesos [entradas, saídas]. Ajusta a escala às duas dimensões; útil com tanh e sigmoid.", "",
            (shape, _) => InitializeWeights(shape, false)),
        new("He uniforme", false, "Pesos [entradas, saídas]. Ajusta a escala à quantidade de entradas; útil com ReLU.", "",
            (shape, _) => InitializeWeights(shape, true)),
        RepeatValue,
        ElementValues
    ];

    private static int Count(int[] shape) => shape.Aggregate(1, (count, dimension) => count * dimension);

    private static float[] InitializeWeights(int[] shape, bool he)
    {
        if (shape.Length != 2)
            throw new ArgumentException("Xavier e He exigem uma matriz de pesos no formato [entradas, saídas].");

        var tensor = he ? TensorInitialization.HeUniform(shape[0], shape[1])
            : TensorInitialization.XavierUniform(shape[0], shape[1]);

        return tensor.Data.ToArray();
    }

    public static OperationTool Find(NetworkOperation operation) => Operations.First(tool => tool.Operation == operation);
}
