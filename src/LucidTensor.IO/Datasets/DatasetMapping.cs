namespace LucidTensor.IO.Datasets;

/// <summary>Converts a field to one numeric value or a vector of categorical indicators.</summary>
public enum FieldEncoding
{
    Numeric,
    OneHot
}

/// <summary>Fields assigned to one input or output node, in row-major element order.</summary>
public sealed record TensorMapping(Guid NodeId, IReadOnlyList<string> Fields);

/// <summary>Explicit text replacements applied before numeric conversion or categorical encoding.</summary>
public sealed record FieldTransform(
    string FieldKey,
    FieldEncoding Encoding,
    IReadOnlyDictionary<string, string>? Replacements = null);

/// <summary>Independent policies for absent values and records that fail numeric conversion.</summary>
public sealed record DatasetMappingOptions(bool SkipMissingRows = false, bool SkipInvalidRows = false, char DecimalSeparator = '.');

/// <summary>A rejected record and the reason reported during reading or mapping.</summary>
public sealed record DatasetIssue(int Record, string Reason);
