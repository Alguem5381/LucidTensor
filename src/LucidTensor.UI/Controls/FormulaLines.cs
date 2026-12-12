using System.Collections.ObjectModel;

namespace LucidTensor.UI.Controls;

// Preserve each line's control while its expression changes, so formula transitions can run.
public sealed class FormulaLines : ObservableCollection<FormulaLineViewModel>
{
    public void Present(IReadOnlyList<string> expressions)
    {
        while (Count > expressions.Count)
            RemoveAt(Count - 1);

        while (Count < expressions.Count)
            Add(new FormulaLineViewModel());

        for (var index = 0; index < expressions.Count; index++)
            this[index].Latex = expressions[index];
    }
}
