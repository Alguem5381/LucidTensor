using Avalonia;
using Avalonia.Animation;
using Avalonia.Controls;
using Avalonia.Media;
using Avalonia.Threading;
using Avalonia.VisualTree;

using CSharpMath.Avalonia;

namespace LucidTensor.UI.Controls;

// Keep the previous formula during a short fade; no symbol matching or mathematical rewriting is involved.
public sealed class FormulaView : UserControl
{
    public static readonly StyledProperty<string> LaTeXProperty =
        AvaloniaProperty.Register<FormulaView, string>(nameof(LaTeX), "");
    private MathView _current = CreateMathView();
    private MathView _previous = CreateMathView();
    private readonly DispatcherTimer _clearTimer = new(DispatcherPriority.Input, Dispatcher.UIThread) { Interval = TimeSpan.FromMilliseconds(260) };

    public string LaTeX
    {
        get => GetValue(LaTeXProperty);
        set => SetValue(LaTeXProperty, value);
    }

    public string? ErrorMessage => _current.ErrorMessage;

    public FormulaView()
    {
        _previous.Opacity = 0;
        Content = new Grid { Children = { _previous, _current } };
        _clearTimer.Tick += (_, _) => ClearPrevious();
        DetachedFromVisualTree += (_, _) => ClearPrevious();
    }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);

        if (change.Property == FontSizeProperty)
            _current.FontSize = _previous.FontSize = (float)FontSize;
        else if (change.Property == LaTeXProperty)
            PresentFormula();
    }

    private void PresentFormula()
    {
        _clearTimer.Stop();

        if (!this.IsAttachedToVisualTree())
        {
            _current.LaTeX = LaTeX;
            _current.Opacity = string.IsNullOrEmpty(LaTeX) ? 0 : 1;
            _previous.Opacity = 0;
            ClearPrevious();

            return;
        }

        (_current, _previous) = (_previous, _current);
        _current.LaTeX = LaTeX;
        _current.Opacity = string.IsNullOrEmpty(LaTeX) ? 0 : 1;
        _previous.Opacity = 0;
        _clearTimer.Start();
    }

    private void ClearPrevious()
    {
        _clearTimer.Stop();
        _previous.LaTeX = "";
    }

    private static MathView CreateMathView() => new()
    {
        Padding = new CSharpMath.Structures.Thickness(2, 7, 2, 7),
        LineStyle = CSharpMath.Atom.LineStyle.Display,
        EnablePanning = false,
        Opacity = 0,
        TextColor = Color.Parse("#1E293B"),
        Transitions = [new DoubleTransition { Property = OpacityProperty, Duration = TimeSpan.FromMilliseconds(250) }]
    };
}
