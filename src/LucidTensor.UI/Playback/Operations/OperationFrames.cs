namespace LucidTensor.UI.Playback.Operations;

public sealed record CellFocus(
    int TensorDisplayId,
    int? Index = null,
    int? Row = null,
    int? Column = null,
    bool All = false
);

public sealed record OperationFrame(
    string Expression,
    string Substitution,
    IReadOnlyList<CellFocus> Focus,
    string FormulaLatex = "",
    string SubstitutionLatex = ""
);
