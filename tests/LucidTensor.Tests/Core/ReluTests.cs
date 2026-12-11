using LucidTensor.Core;

namespace LucidTensor.Tests.Core;

public class ReluTests
{
    [Fact]
    public void Relu_ZeroesNegativesAndKeepsPositives()
    {
        // Arrange: prepara a entrada.
        var x = new Tensor([-2f, 0f, 0.5f, 3f]);

        // Act: executa a operação testada.
        var y = x.Relu();

        // Assert: confere o resultado.
        float[] expected = [0f, 0f, 0.5f, 3f];
        Assert.Equal(expected, y.Data.ToArray());
    }

    [Fact]
    public void Relu_PassesGradientOnlyWhereInputWasPositive()
    {
        // Arrange: requiresGrad pede ao autograd que calcule o gradiente de x.
        var x = new Tensor([-2f, 0f, 0.5f, 3f], requiresGrad: true);

        // Act: Sum reduz a saída a um único número, ponto de partida do backward.
        var loss = x.Relu().Sum();
        loss.Backward();

        // Assert: Sum entrega g = [1, 1, 1, 1]; o gate deixa passar só onde x > 0.
        float[] expected = [0f, 0f, 1f, 1f];
        Assert.Equal(expected, x.Grad!.Data.ToArray());
    }

    [Fact]
    public void Relu_PreservesShape()
    {
        // Arrange: cria tensor de matriz - requiresGrad calcula gradiente de x
        var x = new Tensor(new float[,] { { -1f, 2f, -3f }, { 4f, -5f, 6f } }, requiresGrad: true);

        //  Act: Executa a operação testada
        var y = x.Relu();
        y.Sum().Backward();

        // Assert: Verifica se a forma (shape) foi preservada
        int[] expectedShape = [2, 3];
        Assert.Equal(expectedShape, y.Shape.ToArray());
        Assert.Equal(expectedShape, x.Grad!.Shape.ToArray());
    }
}
