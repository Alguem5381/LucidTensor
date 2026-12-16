using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;

namespace LucidTensor.UI.Construction;

public partial class NetworkConstructionView : UserControl
{
    private NetworkNodeViewModel? _draggedNode;
    private Point _nodeOffset;
    private Point? _panOrigin;
    private Vector _scrollOrigin;

    public NetworkConstructionView() => InitializeComponent();

    private void NodePressed(object? sender, PointerPressedEventArgs args)
    {
        if (sender is not NetworkNodeView { DataContext: NetworkNodeViewModel node } control ||
            args.Pointer.Type != PointerType.Touch && !args.GetCurrentPoint(control).Properties.IsLeftButtonPressed)
            return;

        if (DataContext is NetworkConstructionViewModel model)
        {
            model.SelectedNode = node;
            model.IsToolsOpen = true;
        }

        _draggedNode = node;
        var point = args.GetPosition(GraphCanvas);
        _nodeOffset = new Point(point.X - node.X, point.Y - node.Y);
        args.Pointer.Capture(control);
        args.Handled = true;
    }

    private void NodeMoved(object? sender, PointerEventArgs args)
    {
        if (_draggedNode is null)
            return;

        var point = args.GetPosition(GraphCanvas);
        _draggedNode.X = Math.Max(24, point.X - _nodeOffset.X);
        _draggedNode.Y = Math.Max(24, point.Y - _nodeOffset.Y);
        args.Handled = true;
    }

    private void PanStarted(object? sender, PointerPressedEventArgs args)
    {
        if (_draggedNode is not null || args.Pointer.Type != PointerType.Touch &&
            !args.GetCurrentPoint(CanvasScroll).Properties.IsLeftButtonPressed)
            return;

        _panOrigin = args.GetPosition(CanvasScroll);
        _scrollOrigin = CanvasScroll.Offset;
        args.Pointer.Capture(CanvasScroll);
        args.Handled = true;
    }

    private void PanMoved(object? sender, PointerEventArgs args)
    {
        if (_panOrigin is not { } start)
            return;

        CanvasScroll.Offset = _scrollOrigin + start - args.GetPosition(CanvasScroll);
        args.Handled = true;
    }

    private void DragEnded(object? sender, PointerReleasedEventArgs args)
    {
        _draggedNode = null;
        _panOrigin = null;
        args.Pointer.Capture(null);
    }

    private void DragLost(object? sender, PointerCaptureLostEventArgs args)
    {
        _draggedNode = null;
        _panOrigin = null;
    }
}
