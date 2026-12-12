using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Graph;

namespace LucidTensor.UI.Playback.State;

// The cursor owns navigation and cell progress. Timers only decide when to advance it.
internal sealed class PlaybackCursor(IReadOnlyList<PlaybackStep> steps)
{
    public int GroupIndex { get; private set; } = -1;
    public int OperationIndex { get; private set; }
    public int SelectedCell { get; private set; }
    public int CompletedCells { get; private set; }
    public PlaybackStep? Step => GroupIndex < 0 ? null : steps[GroupIndex];
    public OperationViewModel? Operation => Step?.Calculations[OperationIndex];
    public int CellCount => Operation is { CanAnimateCells: true } operation ? operation.Output.Snapshot.Data.Count : 0;
    public bool CanAdvanceCell => Operation is not null && CompletedCells < CellCount;
    public bool ReadyToReveal => CanAdvanceCell && CompletedCells == SelectedCell;
    public bool OperationComplete => CompletedCells == CellCount;
    public bool IsAtEnd => Step is not null && GroupIndex == steps.Count - 1 &&
                           OperationIndex == Step.Calculations.Count - 1 && OperationComplete;

    public bool CanMoveOperation(int direction)
        => direction > 0
            ? GroupIndex + 1 < steps.Count || GroupIndex >= 0 && OperationIndex + 1 < steps[GroupIndex].Calculations.Count
            : GroupIndex >= 0;

    public bool CanMoveContext(int direction) => FindContext(direction) != GroupIndex;

    public void MoveOperation(int direction)
    {
        if (GroupIndex >= 0 && direction > 0 && OperationIndex + 1 < steps[GroupIndex].Calculations.Count)
            OperationIndex++;
        else if (direction < 0 && OperationIndex > 0)
            OperationIndex--;
        else
        {
            GroupIndex = Math.Clamp(GroupIndex + direction, -1, steps.Count - 1);
            OperationIndex = direction < 0 && GroupIndex >= 0 ? Math.Max(0, steps[GroupIndex].Calculations.Count - 1) : 0;
        }

        ResetCells();
    }

    public void MoveContext(int direction)
    {
        GroupIndex = FindContext(direction);
        OperationIndex = 0;
        ResetCells();
    }

    public void SelectNextCell()
    {
        if (CanAdvanceCell)
            SelectedCell = CompletedCells;
    }

    public void RevealCell()
    {
        if (CanAdvanceCell)
            CompletedCells = SelectedCell + 1;
    }

    public void CompleteOperation()
    {
        CompletedCells = CellCount;
        SelectedCell = Math.Max(0, CellCount - 1);
    }

    public void Reset()
    {
        GroupIndex = -1;
        OperationIndex = 0;
        ResetCells();
    }

    private void ResetCells() => SelectedCell = CompletedCells = 0;

    private int FindContext(int direction)
    {
        if (steps.Count == 0)
            return GroupIndex;

        if (GroupIndex < 0)
            return direction > 0 ? 0 : -1;

        var context = steps[GroupIndex].Phase;
        var index = GroupIndex;

        while (index >= 0 && index < steps.Count && steps[index].Phase == context)
            index += direction;

        if (index >= steps.Count)
            return GroupIndex;

        if (direction < 0 && index >= 0)
        {
            var previous = steps[index].Phase;

            while (index > 0 && steps[index - 1].Phase == previous)
                index--;
        }

        return index;
    }
}
