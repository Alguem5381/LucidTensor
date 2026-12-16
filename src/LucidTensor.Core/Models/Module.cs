namespace LucidTensor.Core;

/// <summary>A base class for grouping trainable parameters and child modules.</summary>
public abstract class Module
{
    private readonly Dictionary<string, Tensor> _parameters = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Module> _modules = new(StringComparer.Ordinal);

    /// <summary>Registers a leaf tensor as a trainable parameter and enables gradient tracking on it.</summary>
    /// <param name="name">A nonempty name unique among this module's parameters and child modules.</param>
    /// <param name="tensor">The leaf tensor to register. Registering the same name again requires the same instance.</param>
    /// <returns>The registered tensor.</returns>
    protected Tensor RegisterParameter(string name, Tensor tensor)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(tensor);

        if (_modules.ContainsKey(name))
            throw new InvalidOperationException($"{name} is already a submodule.");

        if (_parameters.TryGetValue(name, out var existing) && !ReferenceEquals(existing, tensor))
            throw new InvalidOperationException($"Parameter {name} was replaced. Update its " +
                                                $"data instead of replacing its reference.");

        tensor.RequireGradient();

        _parameters[name] = tensor;

        return tensor;
    }

    /// <summary>Registers a child module under a local name.</summary>
    /// <param name="name">A nonempty name unique among this module's parameters and child modules.</param>
    /// <param name="module">The child to register. Registering the same name again requires the same instance.</param>
    /// <returns>The registered module.</returns>
    protected T RegisterModule<T>(string name, T module) where T : Module
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(module);

        if (_parameters.ContainsKey(name))
            throw new InvalidOperationException($"{name} is already a parameter.");

        if (_modules.TryGetValue(name, out var existing) && !ReferenceEquals(existing, module))
            throw new InvalidOperationException($"Submodule {name} was " +
                                                $"replaced after registration.");

        _modules[name] = module;

        return module;
    }

    /// <summary>Returns each parameter once across this module and its descendants.</summary>
    /// <remarks>
    /// Visits local parameters first, then child modules in reverse registration order, depth first.
    /// Shared modules and cycles are visited once; shared tensors appear only once in the result.
    /// </remarks>
    public IReadOnlyList<Tensor> Parameters()
    {
        var result = new List<Tensor>();
        var tensors = new HashSet<Tensor>();

        var modules = GraphTraversal.Traverse(
            this,
            static module => module._modules.Values.Reverse(),
            TraversalOrder.PreOrder);

        foreach (var module in modules)
            result.AddRange(module._parameters.Values.Where(tensors.Add));

        return result.AsReadOnly();
    }
}
