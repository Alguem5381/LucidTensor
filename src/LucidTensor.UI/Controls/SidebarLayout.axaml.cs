using Avalonia;
using Avalonia.Automation;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Threading;

namespace LucidTensor.UI.Controls;

/// <summary>Hosts a full-size page and a sliding, nonmodal side pane.</summary>
public partial class SidebarLayout : UserControl
{
    /// <summary>The shared duration for sliding the pane and removing it from keyboard navigation.</summary>
    public static TimeSpan SlideDuration { get; } = TimeSpan.FromMilliseconds(180);

    private readonly DispatcherTimer _hidePaneTimer = new(DispatcherPriority.Input, Dispatcher.UIThread) { Interval = SlideDuration };

    /// <summary>Inherits the covered page edges so cameras can frame content without resizing the page.</summary>
    public static readonly AttachedProperty<Thickness> OverlayInsetsProperty =
        AvaloniaProperty.RegisterAttached<SidebarLayout, Control, Thickness>("OverlayInsets", inherits: true);
    public static readonly StyledProperty<object?> MainContentProperty =
        AvaloniaProperty.Register<SidebarLayout, object?>(nameof(MainContent));
    public static readonly StyledProperty<object?> PaneContentProperty =
        AvaloniaProperty.Register<SidebarLayout, object?>(nameof(PaneContent));
    public static readonly StyledProperty<string> PaneTitleProperty =
        AvaloniaProperty.Register<SidebarLayout, string>(nameof(PaneTitle), "Menu");
    public static readonly StyledProperty<bool> IsPaneOpenProperty =
        AvaloniaProperty.Register<SidebarLayout, bool>(nameof(IsPaneOpen), true);
    public static readonly StyledProperty<double> PaneWidthProperty =
        AvaloniaProperty.Register<SidebarLayout, double>(nameof(PaneWidth), 176);
    public static readonly StyledProperty<Dock> PanePlacementProperty =
        AvaloniaProperty.Register<SidebarLayout, Dock>(nameof(PanePlacement), Dock.Left);

    public object? MainContent
    {
        get => GetValue(MainContentProperty);
        set => SetValue(MainContentProperty, value);
    }
    public object? PaneContent
    {
        get => GetValue(PaneContentProperty);
        set => SetValue(PaneContentProperty, value);
    }
    public string PaneTitle
    {
        get => GetValue(PaneTitleProperty);
        set => SetValue(PaneTitleProperty, value);
    }
    public bool IsPaneOpen
    {
        get => GetValue(IsPaneOpenProperty);
        set => SetValue(IsPaneOpenProperty, value);
    }
    public double PaneWidth
    {
        get => GetValue(PaneWidthProperty);
        set => SetValue(PaneWidthProperty, value);
    }
    public Dock PanePlacement
    {
        get => GetValue(PanePlacementProperty);
        set => SetValue(PanePlacementProperty, value);
    }

    /// <summary>Gets the page edges covered by ancestor panes.</summary>
    public static Thickness GetOverlayInsets(Control control) => control.GetValue(OverlayInsetsProperty);

    /// <summary>Sets the page edges covered by ancestor panes.</summary>
    public static void SetOverlayInsets(Control control, Thickness value) => control.SetValue(OverlayInsetsProperty, value);

    public SidebarLayout()
    {
        InitializeComponent();
        _hidePaneTimer.Tick += (_, _) =>
        {
            _hidePaneTimer.Stop();

            if (!IsPaneOpen)
                PaneShell.IsVisible = false;
        };
        SizeChanged += (_, _) => UpdatePane();
        AttachedToVisualTree += (_, _) => UpdatePane();
        DetachedFromVisualTree += (_, _) => _hidePaneTimer.Stop();
        UpdatePane();
    }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);

        if (change.Property == IsPaneOpenProperty || change.Property == PaneWidthProperty ||
            change.Property == PanePlacementProperty || change.Property == PaneTitleProperty ||
            change.Property == OverlayInsetsProperty)
            UpdatePane();
    }

    private void UpdatePane()
    {
        if (PaneShell is null)
            return;

        var right = PanePlacement == Dock.Right;
        var width = Bounds.Width > 0 ? Math.Min(PaneWidth, Bounds.Width) : PaneWidth;

        UpdatePaneBounds(right, width);
        UpdatePaneVisibility(right, width);
        UpdateContentInsets(right, width);
        UpdateToggleLabel();
    }

    private void UpdatePaneBounds(bool right, double width)
    {
        PaneShell.HorizontalAlignment = PaneToggle.HorizontalAlignment = right ? HorizontalAlignment.Right : HorizontalAlignment.Left;
        PaneShell.BorderThickness = right ? new Thickness(1, 0, 0, 0) : new Thickness(0, 0, 1, 0);
        PaneShell.Width = width;
        PaneHeading.Margin = right ? new Thickness(16, 0, 56, 0) : new Thickness(56, 0, 8, 0);
    }

    private void UpdatePaneVisibility(bool right, double width)
    {
        _hidePaneTimer.Stop();
        PaneShell.IsHitTestVisible = IsPaneOpen;

        if (IsPaneOpen)
            PaneShell.IsVisible = true;
        else if (PaneShell.IsKeyboardFocusWithin)
            PaneToggle.Focus();

        ((TranslateTransform)PaneShell.RenderTransform!).X = IsPaneOpen ? 0 : right ? width : -width;

        if (!IsPaneOpen)
            _hidePaneTimer.Start();
    }

    private void UpdateContentInsets(bool right, double width)
    {
        var inherited = GetOverlayInsets(this);
        var coveredWidth = IsPaneOpen ? width : 0;
        SetOverlayInsets(MainSurface, new Thickness(
            right ? inherited.Left : Math.Max(inherited.Left, coveredWidth),
            inherited.Top,
            right ? Math.Max(inherited.Right, coveredWidth) : inherited.Right,
            inherited.Bottom));
    }

    private void UpdateToggleLabel()
    {
        var label = $"{(IsPaneOpen ? "Recolher" : "Abrir")} {PaneTitle.ToLowerInvariant()}";
        ToolTip.SetTip(PaneToggle, label);
        AutomationProperties.SetName(PaneToggle, label);
    }

    private void TogglePane(object? sender, RoutedEventArgs args)
        => SetCurrentValue(IsPaneOpenProperty, !IsPaneOpen);

    protected override void OnKeyDown(KeyEventArgs args)
    {
        base.OnKeyDown(args);

        if (args.Key != Key.Escape || !IsPaneOpen || args.Handled)
            return;

        SetCurrentValue(IsPaneOpenProperty, false);
        args.Handled = true;
    }
}
