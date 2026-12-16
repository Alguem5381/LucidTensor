namespace LucidTensor.IO.Datasets;

/// <summary>Reproducible holdout fractions; the remaining records belong to training.</summary>
/// <remarks>Stratification uses one explicitly selected categorical field after replacements.</remarks>
public sealed record DatasetSplitOptions(
    double ValidationFraction = .2,
    double TestFraction = .2,
    int Seed = 42,
    string? StratifyFieldKey = null);

/// <summary>Record indices assigned once, before fitting categorical encodings.</summary>
internal sealed record DatasetSplit(int[] Training, int[] Validation, int[] Test)
{
    public static DatasetSplit Create(int count, DatasetSplitOptions options, Func<int, string>? category)
    {
        if (!double.IsFinite(options.ValidationFraction) || !double.IsFinite(options.TestFraction) ||
            options.ValidationFraction < 0 || options.TestFraction < 0 ||
            options.ValidationFraction + options.TestFraction >= 1)
            throw new FormatException("Validação e teste devem somar menos de 100%, sem proporções negativas.");

        var random = new Random(options.Seed);
        var groups = category is null
            ? [Enumerable.Range(0, count).ToArray()]
            : Enumerable.Range(0, count).GroupBy(category).OrderBy(group => group.Key, StringComparer.Ordinal)
                .Select(group => group.ToArray()).ToArray();
        var training = new List<int>();
        var validation = new List<int>();
        var test = new List<int>();

        foreach (var group in groups)
        {
            var required = 1 + (options.ValidationFraction > 0 ? 1 : 0) + (options.TestFraction > 0 ? 1 : 0);

            if (group.Length < required)
                throw new FormatException(category is null
                    ? "Não há amostras suficientes para os conjuntos escolhidos."
                    : "Cada categoria precisa ter amostras para treino e para cada conjunto reservado. Reduza as divisões ou desative a estratificação.");

            random.Shuffle(group);
            var validationCount = ReservedCount(group.Length, options.ValidationFraction);
            var testCount = ReservedCount(group.Length, options.TestFraction);

            if (validationCount + testCount >= group.Length)
                throw new FormatException("As proporções deixam uma categoria sem amostras de treino. Reduza validação ou teste.");

            validation.AddRange(group.Take(validationCount));
            test.AddRange(group.Skip(validationCount).Take(testCount));
            training.AddRange(group.Skip(validationCount + testCount));
        }

        return new DatasetSplit([.. training.Order()], [.. validation.Order()], [.. test.Order()]);
    }

    private static int ReservedCount(int count, double fraction)
        => fraction == 0 ? 0 : Math.Max(1, (int)Math.Round(count * fraction, MidpointRounding.AwayFromZero));
}
