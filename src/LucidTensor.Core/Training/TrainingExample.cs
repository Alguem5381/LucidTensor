using System.Collections.ObjectModel;

namespace LucidTensor.Core;

/// <summary>Inputs and expected outputs for one training step, keyed by network node ID.</summary>
public sealed record TrainingExample
{
    private readonly Tensor? _input;
    private readonly Tensor? _target;
    /// <summary>Explicit input bindings; empty when constructed with an unbound input-and-target pair.</summary>
    public IReadOnlyDictionary<Guid, Tensor> Inputs { get; }
    /// <summary>Explicit target bindings; empty when constructed with an unbound input-and-target pair.</summary>
    public IReadOnlyDictionary<Guid, Tensor> Targets { get; }
    /// <summary>The sole input tensor. Throws when the example contains multiple inputs.</summary>
    public Tensor Input => _input ?? Inputs.Values.Single();
    /// <summary>The sole target tensor. Throws when the example contains multiple targets.</summary>
    public Tensor Target => _target ?? Targets.Values.Single();

    /// <summary>Creates an example for a network with exactly one input and one output.</summary>
    public TrainingExample(Tensor input, Tensor target)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(target);
        _input = input;
        _target = target;
        Inputs = new ReadOnlyDictionary<Guid, Tensor>(new Dictionary<Guid, Tensor>());
        Targets = new ReadOnlyDictionary<Guid, Tensor>(new Dictionary<Guid, Tensor>());
    }

    /// <summary>Copies the binding dictionaries. Tensor values are read by training without being modified.</summary>
    public TrainingExample(IReadOnlyDictionary<Guid, Tensor> inputs, IReadOnlyDictionary<Guid, Tensor> targets)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(targets);
        Inputs = new ReadOnlyDictionary<Guid, Tensor>(new Dictionary<Guid, Tensor>(inputs));
        Targets = new ReadOnlyDictionary<Guid, Tensor>(new Dictionary<Guid, Tensor>(targets));
    }

    internal IReadOnlyDictionary<Guid, Tensor> BindInputs(Network network)
        => _input is not null ? new Dictionary<Guid, Tensor> { [network.InputId] = _input } : Inputs;
    internal IReadOnlyDictionary<Guid, Tensor> BindTargets(Network network)
        => _target is not null ? new Dictionary<Guid, Tensor> { [network.OutputId] = _target } : Targets;
}
