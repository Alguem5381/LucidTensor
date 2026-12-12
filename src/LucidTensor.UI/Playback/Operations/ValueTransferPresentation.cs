namespace LucidTensor.UI.Playback.Operations;

internal sealed class ValueTransferPresentation(
    string name,
    string displayName,
    string resultName,
    string glyph,
    string symbolPrefix = "c")
    : OperationPresentation(name, displayName, resultName, glyph, symbolPrefix, CellCalculations.CopyElement);
