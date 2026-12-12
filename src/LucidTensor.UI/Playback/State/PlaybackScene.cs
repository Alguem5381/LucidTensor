using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.Graph;
using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.Playback.State;

internal static class PlaybackScene
{
    public static void Present(
        PlaybackGraph graph,
        PlaybackCursor cursor,
        IReadOnlyList<CellFocus> focus,
        bool clearIntermediates,
        bool showUpdateCalculations)
    {
        var operations = graph.Steps.SelectMany(step => step.Calculations).ToArray();
        var hiddenUpdates = clearIntermediates && !showUpdateCalculations;
        var updateResults = hiddenUpdates
            ? operations.Where(operation => operation.Phase == PlaybackPhase.Update)
                .Select(operation => operation.Output).ToHashSet()
            : [];
        var visible = new HashSet<TensorViewModel>();
        TensorViewModel? currentResult = null;

        if (graph.InitialValues.Count > 0)
            visible.UnionWith(graph.InitialValues);
        else if (graph.Tensors.Count > 0)
            visible.Add(graph.Tensors[0]);

        foreach (var operation in operations)
        {
            operation.IsVisible = false;
            operation.IsActive = false;
        }

        // Reconstruct the visible state from the cursor; rewinding never undoes tensor calculations.
        for (var index = 0; index <= cursor.GroupIndex; index++)
        {
            var calculations = graph.Steps[index].Calculations;

            for (var calculation = 0; calculation < calculations.Count; calculation++)
            {
                if (index == cursor.GroupIndex && calculation > cursor.OperationIndex)
                    break;

                var operation = calculations[calculation];
                operation.IsVisible = true;
                operation.IsActive = index == cursor.GroupIndex && calculation == cursor.OperationIndex;

                if (operation.IsActive)
                    currentResult = operation.Output;

                foreach (var input in operation.Inputs)
                    visible.Add(input);

                visible.Add(operation.Output);
            }
        }

        foreach (var tensor in graph.Tensors)
        {
            tensor.IsVisible = visible.Contains(tensor);
            var intermediate = (tensor.IsGradient || tensor.IsBackwardOnly) && !tensor.KeepAfterBackward;
            tensor.Opacity = clearIntermediates && intermediate ? 0 : 1;

            if (updateResults.Contains(tensor))
                tensor.IsVisible = false;

            var visibleValues = tensor == currentResult && !cursor.OperationComplete
                ? cursor.CompletedCells
                : int.MaxValue;
            tensor.Present(focus, tensor.IsVisible ? visibleValues : 0);
        }

        if (!clearIntermediates)
            return;

        foreach (var operation in operations)
            if (operation.Phase == PlaybackPhase.Backward || hiddenUpdates && operation.Phase == PlaybackPhase.Update)
                operation.IsVisible = false;
    }
}
