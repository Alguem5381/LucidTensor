using LucidTensor.Core.Diagnostics;

namespace LucidTensor.Core;

public sealed partial class Tensor
{
    /// <summary>Rank-2 matrix multiplication, or elementwise multiplication when either operand is rank zero.</summary>
    /// <param name="a">The left matrix of shape [m, n], or a scalar.</param>
    /// <param name="b">The right matrix of shape [n, p], or a scalar.</param>
    /// <returns>A matrix of shape [m, p], or the nonscalar operand's shape when scaling.</returns>
    /// <remarks>Vector products use <see cref="Dot"/>. Elementwise products use <see cref="MultiplyElements"/>.</remarks>
    public static Tensor operator *(Tensor a, Tensor b)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);

        if (a.Rank == 0 || b.Rank == 0)
            return a.MultiplyElements(b);

        if (a.Rank != 2 || b.Rank != 2 || a._shape[1] != b._shape[0])
            throw new ArgumentException("Matrix multiplication requires [m,n] and [n,p].");

        var rows = a._shape[0];
        var inner = a._shape[1];
        var cols = b._shape[1];

        if ((long)rows * cols > int.MaxValue)
            throw new ArgumentException("Result is too large.");

        var data = new float[rows * cols];

        for (var row = 0; row < rows; row++)
        for (var col = 0; col < cols; col++)
        {
            double sum = 0;

            for (var index = 0; index < inner; index++)
                sum += (double)a[row, index] * b[index, col];

            data[row * cols + col] = (float)sum;
        }

        return Record(new Tensor([rows, cols], data), "MatMul", [a, b],
            g => [g * b.Transpose(), a.Transpose() * g]);
    }

    /// <summary>Returns a rank-two tensor with rows and columns exchanged.</summary>
    /// <exception cref="InvalidOperationException">This tensor does not have rank two.</exception>
    public Tensor Transpose()
    {
        if (Rank != 2)
            throw new InvalidOperationException("Transpose requires rank 2.");

        var rows = _shape[0];
        var cols = _shape[1];
        var data = new float[Length];

        for (var row = 0; row < rows; row++)
        for (var col = 0; col < cols; col++)
            data[col * rows + row] = this[row, col];

        return Record(new Tensor([cols, rows], data), "Transpose", [this], g => [g.Transpose()]);
    }

    /// <summary>Returns the scalar dot product of two rank-one vectors of equal length.</summary>
    /// <param name="other">The vector to multiply with this vector.</param>
    /// <exception cref="ArgumentException">Either operand is not rank one, or their lengths differ.</exception>
    public Tensor Dot(Tensor other)
    {
        ArgumentNullException.ThrowIfNull(other);

        if (Rank != 1 || other.Rank != 1 || Length != other.Length)
            throw new ArgumentException("Dot requires vectors of equal length.", nameof(other));

        double sum = 0;

        for (var i = 0; i < Length; i++)
            sum += (double)_data[i] * other._data[i];

        // Mantemos g como tensor nas multiplicações para preservar sua conexão
        // no snapshot. Extrair g.Item() perderia essa origem ao recriar um escalar.
        return Record(Scalar((float)sum), "Dot", [this, other],
            g => [other.MultiplyElements(g), MultiplyElements(g)]);
    }

    /// <summary>Returns the sum of all elements as a rank-zero tensor.</summary>
    public Tensor Sum()
    {
        double sum = _data.Aggregate<float, double>(0, (current, value) => current + value);

        return Record(Scalar((float)sum), "Sum", [this],
            g => [ExpandGradient(g)]);
    }

    private Tensor ExpandGradient(Tensor gradient)
    {
        // Cada elemento de uma soma recebe o mesmo gradiente escalar. A expansão
        // é registrada explicitamente para que sua origem apareça na foto.
        var expanded = new Tensor(_shape, [.. Enumerable.Repeat(gradient.Item(), Length)]);
        SnapshotBuilder.Record(expanded, "Broadcast", [gradient]);

        return expanded;
    }

    /// <summary>Returns the arithmetic mean of all elements as a rank-zero tensor.</summary>
    public Tensor Mean()
    {
        double sum = _data.Aggregate<float, double>(0, (current, value) => current + value);

        return Record(Scalar((float)(sum / Length)), "Mean", [this],
            gradient => [ExpandGradient(gradient / Length)]);
    }
}
