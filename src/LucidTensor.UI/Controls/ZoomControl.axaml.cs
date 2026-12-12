using Avalonia;
using Avalonia.Controls;
using Avalonia.Interactivity;

namespace LucidTensor.UI.Controls;

public partial class ZoomControl : UserControl
{
    public static readonly StyledProperty<double> ValueProperty =
        AvaloniaProperty.Register<ZoomControl, double>(nameof(Value), 1);

    public double Value
    {
        get => GetValue(ValueProperty);
        set => SetValue(ValueProperty, value);
    }

    public ZoomControl() => InitializeComponent();

    private void ResetZoom(object? sender, RoutedEventArgs args) => SetCurrentValue(ValueProperty, 1);
}
