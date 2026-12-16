using System.Collections.ObjectModel;

namespace LucidTensor.Core;

/// <summary>Independent copies of the optimizer state and settings used in one parameter update.</summary>
public sealed class OptimizerStepDetails
{
    /// <summary>The one-based update number for this parameter.</summary>
    public long Step { get; }
    /// <summary>The scalar hyperparameters used by the update.</summary>
    public IReadOnlyDictionary<string, float> Settings { get; }
    /// <summary>Named states before and during the calculation, copied independently of subsequent training.</summary>
    public IReadOnlyDictionary<string, IReadOnlyList<double>> Values { get; }

    internal OptimizerStepDetails(
        long step,
        Dictionary<string, float> settings,
        Dictionary<string, double[]> values)
    {
        Step = step;
        Settings = new ReadOnlyDictionary<string, float>(new Dictionary<string, float>(settings));
        Values = new ReadOnlyDictionary<string, IReadOnlyList<double>>(values.ToDictionary(
            pair => pair.Key, pair => (IReadOnlyList<double>)Array.AsReadOnly((double[])pair.Value.Clone())));
    }
}
