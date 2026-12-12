namespace LucidTensor.Core;

/// <summary>The role of a node in a network definition.</summary>
public enum NetworkNodeKind
{
    /// <summary>A tensor supplied when the network is evaluated.</summary>
    Input,
    /// <summary>A tensor whose values can be updated during training.</summary>
    Parameter,
    /// <summary>A tensor with fixed values.</summary>
    Constant,
    /// <summary>A calculation whose operands are other nodes.</summary>
    Operation
}

/// <summary>The calculations available when connecting network nodes.</summary>
/// <remarks>Elementwise binary operations require matching shapes unless one operand is a rank-zero scalar.</remarks>
public enum NetworkOperation
{
    /// <summary>Elementwise addition of two operands.</summary>
    Add,
    /// <summary>Elementwise subtraction of the second operand from the first.</summary>
    Subtract,
    /// <summary>Elementwise multiplication of two operands.</summary>
    MultiplyElements,
    /// <summary>Elementwise division of the first operand by the second.</summary>
    Divide,
    /// <summary>Matrix multiplication of shapes [m, n] and [n, p], or scalar multiplication if either operand has rank zero.</summary>
    MatMul,
    /// <summary>The square of each element of one operand.</summary>
    Square,
    /// <summary>Exchanges the rows and columns of one rank-two operand.</summary>
    Transpose,
    /// <summary>The scalar dot product of two rank-one operands of equal length.</summary>
    Dot,
    /// <summary>The sum of all elements of one operand, as a rank-zero tensor.</summary>
    Sum,
    /// <summary>The arithmetic mean of all elements of one operand, as a rank-zero tensor.</summary>
    Mean,
    /// <summary>Elementwise rectified linear activation.</summary>
    Relu,
    /// <summary>Elementwise rectified linear activation with a configurable negative slope.</summary>
    LeakyRelu,
    /// <summary>Elementwise logistic sigmoid.</summary>
    Sigmoid,
    /// <summary>Elementwise hyperbolic tangent.</summary>
    Tanh,
    /// <summary>Probabilities normalized along a configurable dimension.</summary>
    Softmax
}
