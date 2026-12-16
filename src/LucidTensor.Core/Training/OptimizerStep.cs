namespace LucidTensor.Core;

// Prepare every update before committing values or optimizer state, so invalid inputs cannot produce a partial step.
internal static class OptimizerStep
{
    public static IReadOnlyList<OptimizerStepDetails?> Run(
        IReadOnlyList<Tensor> parameters,
        float learningRate,
        bool capture,
        Func<Tensor, Tensor, bool, OptimizerProposal> propose)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        var unique = new HashSet<Tensor>();

        foreach (var parameter in parameters)
        {
            if (parameter is null || !unique.Add(parameter) || !parameter.IsLeaf ||
                parameter.Grad is not { } gradient || !parameter.HasSameShape(gradient))
                throw new InvalidOperationException("Each parameter must be a distinct leaf with a gradient of the same shape.");

            for (var index = 0; index < parameter.Length; index++)
                if (!float.IsFinite(parameter.Data[index]) || !float.IsFinite(gradient.Data[index]))
                    throw new InvalidOperationException("Parameters and gradients must be finite.");
        }

        using var noGrad = Autograd.NoGrad();
        var proposals = new OptimizerProposal[parameters.Count];

        for (var index = 0; index < parameters.Count; index++)
        {
            var parameter = parameters[index];
            var proposal = propose(parameter, parameter.Grad!, capture);

            if (!parameter.HasSameShape(proposal.Direction))
                throw new InvalidOperationException("Optimizer update shapes must match their parameters.");

            for (var element = 0; element < parameter.Length; element++)
                if (!float.IsFinite(proposal.Direction.Data[element]) ||
                    !float.IsFinite(parameter.Data[element] - learningRate * proposal.Direction.Data[element]))
                    throw new InvalidOperationException("The optimizer update is not finite. Reduce the learning rate or gradient magnitude.");

            proposals[index] = proposal;
        }

        for (var index = 0; index < parameters.Count; index++)
        {
            parameters[index].AddInPlace(proposals[index].Direction, -learningRate);
            proposals[index].Commit?.Invoke();
        }

        return capture ? Array.AsReadOnly(proposals.Select(proposal => proposal.Details).ToArray()) : [];
    }
}

internal sealed record OptimizerProposal(Tensor Direction, Action? Commit = null, OptimizerStepDetails? Details = null);
