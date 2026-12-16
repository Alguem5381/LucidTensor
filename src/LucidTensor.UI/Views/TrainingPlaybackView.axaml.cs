using Avalonia;
using Avalonia.Animation;
using Avalonia.Animation.Easings;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Threading;

using LucidTensor.UI.ViewModels;
using LucidTensor.UI.Playback.State;
using LucidTensor.UI.Controls;

namespace LucidTensor.UI.Views;

public partial class TrainingPlaybackView : UserControl
{
    private readonly ScaleTransform _scale = new(1, 1);
    private readonly TranslateTransform _translation = new();
    private TrainingPlaybackViewModel? _model;
    private Point? _dragPosition;
    private bool _overlayVisible;
    private readonly DispatcherTimer _hideOverlayTimer = new(DispatcherPriority.Input, Dispatcher.UIThread) { Interval = TimeSpan.FromMilliseconds(260) };

    public TrainingPlaybackView()
    {
        InitializeComponent();

        Graph.RenderTransform = new TransformGroup { Children = { _scale, _translation } };

        DataContextChanged += (_, _) => ObserveModel(DataContext as TrainingPlaybackViewModel);
        AttachedToVisualTree += (_, _) => ObserveModel(DataContext as TrainingPlaybackViewModel);
        DetachedFromVisualTree += (_, _) =>
        {
            ObserveModel(null);
            _hideOverlayTimer.Stop();
            _overlayVisible = false;
            FocusOverlay.IsVisible = OverlayLeader.IsVisible = false;
            FocusOverlay.Opacity = OverlayLeader.Opacity = 0;
        };
        _hideOverlayTimer.Tick += (_, _) =>
        {
            _hideOverlayTimer.Stop();

            if (!_overlayVisible)
                FocusOverlay.IsVisible = OverlayLeader.IsVisible = false;
        };

        Viewport.SizeChanged += (_, _) => FocusOperation();
        FocusOverlay.SizeChanged += (_, _) => PositionOverlay();
        _scale.PropertyChanged += (_, args) =>
        {
            if (args.Property == ScaleTransform.ScaleXProperty)
                PlaybackZoom.SetCurrentValue(ZoomControl.ValueProperty, _scale.ScaleX);

            PositionOverlay();
        };
        PlaybackZoom.PropertyChanged += (_, args) =>
        {
            if (args.Property == ZoomControl.ValueProperty && Math.Abs(PlaybackZoom.Value - _scale.ScaleX) > .0001)
                Zoom(PlaybackZoom.Value / _scale.ScaleX, Viewport.Bounds.Center);
        };
        _translation.PropertyChanged += (_, _) => PositionOverlay();
    }

    private void ObserveModel(TrainingPlaybackViewModel? model)
    {
        if (ReferenceEquals(_model, model))
            return;

        if (_model is not null)
        {
            _model.Pause();
            _model.FocusRequested -= OnFocusRequested;
            _model.StateChanged -= OnStateChanged;
        }

        _model = model;

        if (_model is not null)
        {
            _model.FocusRequested += OnFocusRequested;
            _model.StateChanged += OnStateChanged;
        }

        Dispatcher.UIThread.Post(FocusOperation);
    }

    private void OnStateChanged(object? sender, EventArgs args) => PositionOverlay();

    private bool IsCompact => Viewport.Bounds.Width < 640;
    private double OverlayWidth => Math.Clamp(Viewport.Bounds.Width * .32, 270, 350);
    private double CompactOverlayHeight => Math.Clamp(Viewport.Bounds.Height * .38, 180, 300);
    private double ToolbarSpace => PlaybackToolbar.Bounds.Width + 24;
    private double ContentTop => PhaseBadge.Bounds.Bottom + 12;

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);

        if (change.Property == SidebarLayout.OverlayInsetsProperty)
            Dispatcher.UIThread.Post(FocusOperation);
    }

    private void OnFocusRequested(object? sender, EventArgs args) => FocusOperation();

    private void FocusOperation()
    {
        if (_model is null || Viewport.Bounds.Width <= 0 || Viewport.Bounds.Height <= 0)
            return;

        var bounds = _model.GetFocusBounds();

        var insets = SidebarLayout.GetOverlayInsets(this);
        var explaining = _model.ShowOverlay && _model.ActiveStep is not null;
        var contentWidth = Viewport.Bounds.Width - insets.Left - insets.Right - ToolbarSpace - 24
            - (explaining && !IsCompact ? OverlayWidth + 16 : 0);

        GoalPanel.Width = Math.Max(240, contentWidth);
        var explanationHeight = explaining && IsCompact ? CompactOverlayHeight + 12 : 0;
        GoalPanel.Margin = new Thickness(insets.Left + 12, 12, insets.Right + 72, explanationHeight + 12);

        var contentBottom = Viewport.Bounds.Height - 12 - explanationHeight - (_model.ShowGoalOverlay ? GoalPanel.Height + 12 : 0);
        var available = new Rect(insets.Left + 12, ContentTop, Math.Max(1, contentWidth), Math.Max(1, contentBottom - ContentTop));
        var zoom = Math.Clamp(Math.Min(available.Width / bounds.Width, available.Height / bounds.Height), .15, 1);

        // On a narrow screen, preserve readable values and let the user pan to the other operands.
        if (IsCompact && zoom < .75 && _model.ActiveOperation is { } active)
        {
            bounds = new Rect(active.Output.X, active.Output.Y, active.Output.Width, active.Output.Height).Inflate(24);
            zoom = Math.Clamp(Math.Min(available.Width / bounds.Width, available.Height / bounds.Height), .65, 1);
        }

        SetCameraTransitions(true);

        _scale.ScaleX = _scale.ScaleY = zoom;
        _translation.X = available.Center.X - bounds.Center.X * zoom;
        _translation.Y = available.Center.Y - bounds.Center.Y * zoom;

        PositionOverlay();
    }

    private void PositionOverlay()
    {
        var visible = _model is { ShowOverlay: true, ActiveStep: not null } && Viewport.Bounds.Height > 32;

        var active = _model?.ActiveOperation;

        var anchorBounds = active is not null
            ? new Rect(active.Output.X, active.Output.Y, active.Output.Width, active.Output.Height)
            : _model?.GetFocusBounds() ?? default;

        var anchor = new Point(anchorBounds.Right * _scale.ScaleX + _translation.X,
            anchorBounds.Center.Y * _scale.ScaleY + _translation.Y);

        var projected = new Rect(
            anchorBounds.X * _scale.ScaleX + _translation.X,
            anchorBounds.Y * _scale.ScaleY + _translation.Y,
            anchorBounds.Width * _scale.ScaleX,
            anchorBounds.Height * _scale.ScaleY);

        visible &= IsCompact || projected.Intersects(new Rect(Viewport.Bounds.Size));
        SetOverlayVisibility(visible);
        OverlayLeader.IsVisible = visible && !IsCompact;

        if (!visible)
            return;

        // The explanation is an unscaled viewport layer, anchored to the focused result.
        var insets = SidebarLayout.GetOverlayInsets(this);
        var availableWidth = Viewport.Bounds.Width - insets.Left - insets.Right - 24;
        FocusOverlay.Width = Math.Max(1, IsCompact ? availableWidth : Math.Min(OverlayWidth, availableWidth - ToolbarSpace));
        FocusOverlay.Height = IsCompact ? CompactOverlayHeight : double.NaN;
        FocusOverlay.MaxHeight = Math.Max(1, IsCompact ? CompactOverlayHeight : Viewport.Bounds.Height - ContentTop - 12);

        var height = Math.Min(FocusOverlay.Bounds.Height > 0 ? FocusOverlay.Bounds.Height : 200,
            FocusOverlay.MaxHeight);

        var x = IsCompact ? insets.Left + 12
            : Viewport.Bounds.Width - insets.Right - ToolbarSpace - FocusOverlay.Width - 12;
        var y = IsCompact ? Viewport.Bounds.Height - height - 12
            : Math.Clamp(anchor.Y - height / 2, ContentTop,
                Math.Max(ContentTop, Viewport.Bounds.Height - height - 12));

        Canvas.SetLeft(FocusOverlay, x);
        Canvas.SetTop(FocusOverlay, y);

        OverlayLeader.StartPoint = anchor;
        OverlayLeader.EndPoint = new Point(x, y + height / 2);
    }

    private void SetOverlayVisibility(bool visible)
    {
        if (_overlayVisible == visible)
            return;

        _overlayVisible = visible;
        _hideOverlayTimer.Stop();
        FocusOverlay.IsHitTestVisible = visible;

        if (visible)
            FocusOverlay.IsVisible = OverlayLeader.IsVisible = true;

        FocusOverlay.Opacity = OverlayLeader.Opacity = visible ? 1 : 0;

        // Keep the visual mounted until its fade finishes, including when the camera leaves the focused node.
        if (!visible)
            _hideOverlayTimer.Start();
    }

    private void SetCameraTransitions(bool enabled)
    {
        // Capture the displayed position before replacing transitions, so manual navigation stays continuous.
        var x = _translation.X;
        var y = _translation.Y;

        var zoom = _scale.ScaleX;

        _translation.Transitions = null;
        _scale.Transitions = null;

        _translation.X = x;
        _translation.Y = y;

        _scale.ScaleX = _scale.ScaleY = zoom;

        if (!enabled)
            return;

        var duration = PlaybackTiming.Camera;
        _translation.Transitions =
        [
            new DoubleTransition { Property = TranslateTransform.XProperty, Duration = duration, Easing = new CubicEaseInOut() },
            new DoubleTransition { Property = TranslateTransform.YProperty, Duration = duration, Easing = new CubicEaseInOut() }
        ];

        _scale.Transitions =
        [
            new DoubleTransition { Property = ScaleTransform.ScaleXProperty, Duration = duration, Easing = new CubicEaseInOut() },
            new DoubleTransition { Property = ScaleTransform.ScaleYProperty, Duration = duration, Easing = new CubicEaseInOut() }
        ];
    }

    private void OverlayPointerPressed(object? sender, PointerPressedEventArgs args) => args.Handled = true;
    private void OverlayWheelChanged(object? sender, PointerWheelEventArgs args) => args.Handled = true;

    private void ZoomWheel(object? sender, PointerWheelEventArgs args)
    {
        if (args.Delta.Y == 0)
            return;

        Zoom(args.Delta.Y > 0 ? 1.15 : 1 / 1.15, args.GetPosition(Viewport));

        args.Handled = true;
    }

    private void Zoom(double factor, Point anchor)
    {
        SetCameraTransitions(false);

        var before = _scale.ScaleX;
        var after = Math.Clamp(before * factor, .2, 2.5);

        _translation.X = anchor.X - (anchor.X - _translation.X) * after / before;
        _translation.Y = anchor.Y - (anchor.Y - _translation.Y) * after / before;

        _scale.ScaleX = _scale.ScaleY = after;
    }

    private void PanStarted(object? sender, PointerPressedEventArgs args)
    {
        var point = args.GetCurrentPoint(Viewport);

        if (args.Pointer.Type != PointerType.Touch &&
            point.Properties is { IsLeftButtonPressed: false, IsMiddleButtonPressed: false })
            return;

        SetCameraTransitions(false);

        _dragPosition = point.Position;

        args.Pointer.Capture(Viewport);
        args.Handled = true;
    }

    private void PanMoved(object? sender, PointerEventArgs args)
    {
        if (_dragPosition is not { } previous)
            return;

        var position = args.GetPosition(Viewport);

        _translation.X += position.X - previous.X;
        _translation.Y += position.Y - previous.Y;

        _dragPosition = position;
    }

    private void PanEnded(object? sender, PointerReleasedEventArgs args)
    {
        _dragPosition = null;

        args.Pointer.Capture(null);
    }

    private void PanCaptureLost(object? sender, PointerCaptureLostEventArgs args) => _dragPosition = null;
}
