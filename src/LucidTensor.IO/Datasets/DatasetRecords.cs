namespace LucidTensor.IO.Datasets;

/// <summary>A field's stable key within a document and its display name.</summary>
public sealed record DatasetField(string Key, string Name);
/// <summary>Values aligned with the table fields; null represents a missing value.</summary>
public sealed record DatasetRow(int Number, IReadOnlyList<string?> Values);

/// <summary>Imported records before numeric conversion or assignment to network inputs and targets.</summary>
public sealed record DatasetTable(IReadOnlyList<DatasetField> Fields, IReadOnlyList<DatasetRow> Rows)
{
    public IReadOnlyList<DatasetIssue> Issues { get; init; } = [];
}
