namespace LucidTensor.Core;

public sealed partial class Tensor
{
    /// <summary>Replaces negative elements with zero, preserving the shape.</summary>
    /// <remarks>The gradient passes through where the input was positive and is zero elsewhere, including at zero.</remarks>
    public Tensor Relu()
    {
        var data = new float[Length];
        var mask = new float[Length];

        for (var i = 0; i < Length; i++)
        {
            var positive = _data[i] > 0;
            data[i] = positive ? _data[i] : 0f;
            mask[i] = positive ? 1f : 0f;
        }

        // A máscara guarda quais entradas eram positivas. Como tensor, ela aparece
        // na foto como operando do cálculo do gradiente.
        var gate = new Tensor(_shape, mask);
        //retorna um objeto tensor
        return Record(new Tensor(_shape, data), "Relu", [this],
            //g é o tensor gradiente, com um valor por elemento da saída da função
            //mede a "relevancia" de cada elemento para variação do loss
            //o gate zera onde a entrada era <=0
            //produzindo o gradiente em relação à entrada
            g => [g.MultiplyElements(gate)]);
    }
}
