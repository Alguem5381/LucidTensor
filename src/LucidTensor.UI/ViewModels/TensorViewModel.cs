using System.Collections.ObjectModel;

using Avalonia;
using Avalonia.Media;
using Avalonia.Media.TextFormatting;

using CommunityToolkit.Mvvm.ComponentModel;

using LucidTensor.Core.Diagnostics;

using LucidTensor.UI.Playback.Operations;

namespace LucidTensor.UI.ViewModels;

public partial class TensorViewModel : ObservableObject
{
    private const int WindowSize = 5;
    private int _firstRow = -1;
    private int _firstColumn = -1;

    public TensorSnapshot Snapshot { get; }

    // A readout has its own identity; several readouts may reference the same snapshot.
    public int Id { get; }
    public bool IsParameter { get; internal set; }
    public bool IsBackwardOnly { get; internal set; }
    public bool IsGradient { get; internal set; }
    public bool KeepAfterBackward { get; internal set; }
    public TensorViewModel? Source { get; internal set; }
    public string Context { get; internal set; } = "";
    public string Name { get; internal set; }
    public string MathSymbol { get; internal set; } = "";
    public int Rows { get; }
    public int Columns { get; }

    [ObservableProperty]
    public partial double X { get; set; }

    [ObservableProperty]
    public partial double Y { get; set; }

    internal Point RestPosition { get; set; }
    internal Point? UpdatePosition { get; set; }
    public double Width => Math.Max(236, Math.Min(Columns, WindowSize) * 68 + 24);
    public bool IsReference => Source is not null;
    public string OriginText => Source is null ? ""
        : Source.IsGradient || Source.IsBackwardOnly ? "da retropropagação" : "da propagação";
    public string Caption => ShapeText + (IsReference ? " · " + OriginText : Context.Length > 0 ? " · " + Context : "");
    public double Height => TextHeight(Name, 13, FontWeight.Bold) + TextHeight(Caption, 11) +
                            MatrixHeight + 36 + (Rows > WindowSize || Columns > WindowSize ? 40 : 0);

    public double MatrixWidth => Math.Min(Columns, WindowSize) * 68;
    public double MatrixHeight => Math.Min(Rows, WindowSize) * 48;
    public string ShapeText => Snapshot.Shape.Count == 0 ? "escalar" : string.Join(" × ", Snapshot.Shape);
    public ObservableCollection<TensorCellViewModel> Cells { get; } = [];

    [ObservableProperty]
    public partial double Opacity { get; set; } = 1;

    [ObservableProperty]
    public partial bool IsVisible { get; set; }

    [ObservableProperty]
    public partial string WindowCaption { get; set; } = "";

    public TensorViewModel(TensorSnapshot snapshot, string name, int? id = null)
    {
        if (snapshot.Shape.Count > 2)
            throw new ArgumentException("The tensor preview supports scalars, vectors and matrices.", nameof(snapshot));

        Snapshot = snapshot;
        Id = id ?? snapshot.Id;
        Name = name;
        Rows = snapshot.Shape.Count == 2 ? snapshot.Shape[0] : 1;
        Columns = snapshot.Shape.Count > 0 ? snapshot.Shape[^1] : 1;
        Present([]);
    }

    public void Present(IReadOnlyList<CellFocus> focus, int visibleValues = int.MaxValue)
    {
        var selections = focus
            .Where(item => item.TensorDisplayId == Id)
            .ToArray();

        var cellIndex = selections.FirstOrDefault(item => item.Index.HasValue)?.Index;
        var row = cellIndex / Columns ?? selections.FirstOrDefault(item => item.Row.HasValue)?.Row ?? 0;
        var column = cellIndex % Columns ?? selections.FirstOrDefault(item => item.Column.HasValue)?.Column ?? 0;

        var firstRow = Math.Clamp(row - WindowSize / 2, 0, Math.Max(0, Rows - WindowSize));
        var firstColumn = Math.Clamp(column - WindowSize / 2, 0, Math.Max(0, Columns - WindowSize));

        // Only the visible window has cell view models, even for a very large tensor.
        if (firstRow != _firstRow || firstColumn != _firstColumn)
        {
            _firstRow = firstRow;
            _firstColumn = firstColumn;
            Cells.Clear();

            for (var displayRow = 0; displayRow < Math.Min(Rows, WindowSize); displayRow++)
            for (var displayColumn = 0; displayColumn < Math.Min(Columns, WindowSize); displayColumn++)
            {
                var index = (firstRow + displayRow) * Columns + firstColumn + displayColumn;
                Cells.Add(new TensorCellViewModel(
                    index,
                    Columns,
                    Snapshot.Data[index],
                    displayRow,
                    displayColumn)
                {
                    ValueOpacity = index < visibleValues ? 1 : 0
                });
            }
        }

        WindowCaption = Rows > WindowSize || Columns > WindowSize
            ? $"Linhas {firstRow + 1}–{firstRow + Math.Min(Rows, WindowSize)} · colunas {firstColumn + 1}–{firstColumn + Math.Min(Columns, WindowSize)}"
            : "";

        foreach (var cell in Cells)
        {
            cell.ValueOpacity = cell.Index < visibleValues ? 1 : 0;
            cell.IsHighlighted = focus.Any(item =>
                item.TensorDisplayId == Id && (
                    item.All || item.Index == cell.Index ||
                    item.Row == cell.Index / Columns ||
                    item.Column == cell.Index % Columns
                )
            );
        }
    }

    private double TextHeight(string text, double size, FontWeight weight = FontWeight.Normal)
    {
        var typeface = new Typeface("avares://LucidTensor.UI/Assets/Fonts#Nunito", weight: weight);
        using var layout = new TextLayout(text, typeface, size, Brushes.Black,
            textWrapping: TextWrapping.Wrap, maxWidth: Width - 24);

        return Math.Ceiling(layout.Height);
    }
}
