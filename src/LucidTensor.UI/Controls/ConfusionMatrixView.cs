using System.Globalization;

using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Controls;

public sealed class ConfusionMatrixView : Control
{
    public static readonly StyledProperty<ConfusionData?> DataProperty =
        AvaloniaProperty.Register<ConfusionMatrixView, ConfusionData?>(nameof(Data));
    private const double LabelWidth = 130;
    private const double CellWidth = 90;
    private const double RowHeight = 38;

    public ConfusionData? Data
    {
        get => GetValue(DataProperty);
        set => SetValue(DataProperty, value);
    }

    static ConfusionMatrixView()
    {
        AffectsMeasure<ConfusionMatrixView>(DataProperty);
        AffectsRender<ConfusionMatrixView>(DataProperty);
    }

    protected override Size MeasureOverride(Size availableSize)
        => Data is { } data
            ? new Size(LabelWidth + data.Labels.Count * CellWidth, (data.Labels.Count + 1) * RowHeight)
            : default;

    public override void Render(DrawingContext context)
    {
        base.Render(context);

        if (Data is not { } data)
            return;

        var maximum = Math.Max(1, data.Counts.Cast<int>().Max());

        for (var row = 0; row < data.Labels.Count; row++)
        {
            DrawLabel(context, data.Labels[row], new Point(8, (row + 1) * RowHeight + 10), LabelWidth - 16);
            DrawLabel(context, data.Labels[row], new Point(LabelWidth + row * CellWidth + 6, 10), CellWidth - 12);

            for (var column = 0; column < data.Labels.Count; column++)
            {
                var rect = new Rect(LabelWidth + column * CellWidth, (row + 1) * RowHeight, CellWidth - 2, RowHeight - 2);
                var opacity = .08 + .55 * data.Counts[row, column] / maximum;
                var brush = new SolidColorBrush(row == column ? Color.Parse("#239BBF") : Color.Parse("#C58A4A"), opacity);
                context.DrawRectangle(brush, null, rect, 3, 3);
                DrawLabel(context, data.Counts[row, column].ToString(CultureInfo.CurrentCulture), rect.TopLeft + new Vector(12, 10), CellWidth - 20);
            }
        }
    }

    private static void DrawLabel(DrawingContext context, string value, Point position, double width)
    {
        var label = new FormattedText(
            value,
            CultureInfo.CurrentCulture,
            FlowDirection.LeftToRight,
            Typeface.Default,
            11,
            Brush.Parse("#263B48"))
        { MaxTextWidth = width, MaxLineCount = 1, Trimming = TextTrimming.CharacterEllipsis };
        context.DrawText(label, position);
    }
}
