using System.Collections.Concurrent;
using System.Globalization;
using System.Xml.Linq;

using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Documents;
using Avalonia.Media;
using Avalonia.Platform;

namespace LucidTensor.UI.Controls;

public enum AppIconKind
{
    Menu,
    Close,
    ChevronDown,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    ArrowDown,
    PreviousContext,
    NextContext,
    Play,
    Pause,
    Clock,
    Restart,
    Arrange,
    Add,
    ZoomIn,
    Search
}

/// <summary>Displays the application's bundled SVG path icons using native vector controls.</summary>
public sealed class AppIcon : Viewbox
{
    private static readonly ConcurrentDictionary<AppIconKind, IconDrawing> Drawings = new();
    private readonly Avalonia.Controls.Shapes.Path _path = new()
    {
        StrokeLineCap = PenLineCap.Round,
        StrokeJoin = PenLineJoin.Round
    };

    public static readonly StyledProperty<AppIconKind> KindProperty =
        AvaloniaProperty.Register<AppIcon, AppIconKind>(nameof(Kind), validate: Enum.IsDefined);

    public static readonly StyledProperty<IBrush?> ForegroundProperty =
        TextElement.ForegroundProperty.AddOwner<AppIcon>();

    public AppIconKind Kind
    {
        get => GetValue(KindProperty);
        set => SetValue(KindProperty, value);
    }

    public IBrush? Foreground
    {
        get => GetValue(ForegroundProperty);
        set => SetValue(ForegroundProperty, value);
    }

    static AppIcon()
    {
        WidthProperty.OverrideDefaultValue<AppIcon>(18);
        HeightProperty.OverrideDefaultValue<AppIcon>(18);
    }

    public AppIcon()
    {
        Child = new Canvas { Width = 24, Height = 24, Children = { _path } };
        IsHitTestVisible = false;
        UpdateDrawing();
    }

    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);

        if (change.Property == KindProperty || change.Property == ForegroundProperty)
            UpdateDrawing();
    }

    private void UpdateDrawing()
    {
        var drawing = Drawings.GetOrAdd(Kind, LoadDrawing);
        _path.Data = drawing.Geometry;
        _path.Fill = drawing.Filled ? Foreground : null;
        _path.Stroke = drawing.Stroked ? Foreground : null;
        _path.StrokeThickness = drawing.StrokeWidth;
    }

    private static IconDrawing LoadDrawing(AppIconKind kind)
    {
        // These assets share a 24-unit view box and one path; this is not a general SVG importer.
        using var stream = AssetLoader.Open(new Uri($"avares://LucidTensor.UI/Assets/Icons/{kind}.svg"));
        var svg = XElement.Load(stream);
        var path = svg.Element(svg.Name.Namespace + "path")!;

        return new IconDrawing(
            Geometry.Parse(path.Attribute("d")!.Value),
            svg.Attribute("fill")?.Value == "currentColor",
            svg.Attribute("stroke")?.Value == "currentColor",
            double.Parse(svg.Attribute("stroke-width")!.Value, CultureInfo.InvariantCulture)
        );
    }

    private sealed record IconDrawing(Geometry Geometry, bool Filled, bool Stroked, double StrokeWidth);
}
