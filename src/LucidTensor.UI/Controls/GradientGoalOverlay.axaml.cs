using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;

namespace LucidTensor.UI.Controls;

public partial class GradientGoalOverlay : UserControl
{
    private (double X, double Offset)? _dragStart;

    public GradientGoalOverlay() => InitializeComponent();

    private void ScrollChain(object? sender, PointerWheelEventArgs args)
    {
        var delta = args.Delta.X == 0 ? args.Delta.Y : args.Delta.X;
        ChainScroll.Offset = ChainScroll.Offset.WithX(ChainScroll.Offset.X - delta * 48);
        args.Handled = true;
    }

    private void DragStarted(object? sender, PointerPressedEventArgs args)
    {
        if (!args.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
            return;

        _dragStart = (args.GetPosition(this).X, ChainScroll.Offset.X);
        args.Pointer.Capture(ChainSurface);
        args.Handled = true;
    }

    private void DragMoved(object? sender, PointerEventArgs args)
    {
        if (_dragStart is not { } start)
            return;

        ChainScroll.Offset = new Vector(start.Offset + start.X - args.GetPosition(this).X, 0);
        args.Handled = true;
    }

    private void DragEnded(object? sender, PointerReleasedEventArgs args)
    {
        _dragStart = null;
        args.Pointer.Capture(null);
    }

    private void DragCaptureLost(object? sender, PointerCaptureLostEventArgs args) => _dragStart = null;
}
