using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

using LucidTensor.IO.Datasets;

namespace LucidTensor.UI.Data;

public partial class FieldSettingsViewModel : ObservableObject
{
    private char _decimalSeparator = '.';
    public DatasetField Field { get; }
    public string Name => Field.Name;
    public int MissingCount { get; }
    public IReadOnlyList<string> Values { get; }
    public IReadOnlyList<string> Interpretations { get; } = ["Automático", "Número", "Categoria (one-hot)"];

    [ObservableProperty]
    public partial string Interpretation { get; set; } = "Automático";

    public bool IsCategorical { get; private set; }
    public int ElementCount { get; private set; } = 1;
    public string Summary { get; private set; } = "";
    public string CategoryPreview { get; private set; } = "";
    public string CategoryHint => $"Cada amostra gera {ElementCount} elementos: 1 na posição da sua categoria e 0 nas demais. Ordem após as substituições:";
    public ObservableCollection<ValueReplacementViewModel> Replacements { get; } = [];

    [ObservableProperty]
    public partial string OriginalText { get; set; } = "";

    [ObservableProperty]
    public partial string ReplacementText { get; set; } = "";

    public FieldSettingsViewModel(DatasetField field, int column, DatasetTable table, char decimalSeparator = '.')
    {
        Field = field;
        var values = table.Rows.Select(row => row.Values[column]).ToArray();
        MissingCount = values.Count(string.IsNullOrWhiteSpace);
        Values = values.Where(value => !string.IsNullOrWhiteSpace(value)).Select(value => value!).Distinct()
            .Order(StringComparer.Ordinal).ToArray();
        Refresh(decimalSeparator);

        if (IsCategorical)
            foreach (var value in Values.Take(256))
            {
                var replacement = new ValueReplacementViewModel(value);
                replacement.PropertyChanged += OnReplacementChanged;
                Replacements.Add(replacement);
            }
    }

    partial void OnInterpretationChanged(string value) => Refresh(_decimalSeparator);

    public void Refresh(char decimalSeparator)
    {
        _decimalSeparator = decimalSeparator;
        var replacements = GetReplacements();
        var values = Values.Concat(MissingCount > 0 ? [""] : [])
            .Select(value => DatasetValues.Transform(value, replacements))
            .Where(value => !string.IsNullOrWhiteSpace(value)).Select(value => value!)
            .Distinct().Order(StringComparer.Ordinal).ToArray();
        var numbers = new List<float>();

        foreach (var value in values)
        {
            if (DatasetValues.TryNumber(value, decimalSeparator, out var number))
                numbers.Add(number);
        }

        // Editing replacements must not change the interpretation inferred from the source column.
        var sourceIsCategorical = Values.Count > 0 && !Values.Any(value =>
            DatasetValues.TryNumber(value, decimalSeparator, out var number) || !float.IsFinite(number));
        IsCategorical = Interpretation == "Categoria (one-hot)" || Interpretation == "Automático" && sourceIsCategorical;
        ElementCount = IsCategorical ? values.Length : 1;
        CategoryPreview = string.Join("\n", values.Take(32).Select((value, index) => $"{index + 1} · {value}"));

        if (values.Length > 32)
            CategoryPreview += $"\n… mais {values.Length - 32} categorias";

        var range = numbers.Count == 0
            ? ""
            : $" · de {numbers.Min().ToString("G6", CultureInfo.InvariantCulture)} a {numbers.Max().ToString("G6", CultureInfo.InvariantCulture)}";
        var invalid = !IsCategorical && values.Length > numbers.Count
            ? $" · {values.Length - numbers.Count} valores distintos inválidos" : "";
        Summary = (IsCategorical ? $"Categórico · {values.Length} categorias" : "Numérico" + range) +
                  $" · {MissingCount} ausentes" + invalid;

        foreach (var property in new[] { nameof(IsCategorical), nameof(ElementCount), nameof(Summary), nameof(CategoryPreview), nameof(CategoryHint) })
            OnPropertyChanged(property);
    }

    [RelayCommand]
    private void AddReplacement()
    {
        var original = string.IsNullOrWhiteSpace(OriginalText) ? "" : OriginalText;
        var entry = Replacements.FirstOrDefault(item => item.Original == original);

        if (entry is null)
        {
            entry = new ValueReplacementViewModel(original);
            entry.PropertyChanged += OnReplacementChanged;
            Replacements.Add(entry);
        }

        entry.Replacement = ReplacementText;
        entry.Enabled = true;
        OriginalText = ReplacementText = "";
    }

    private void OnReplacementChanged(object? sender, PropertyChangedEventArgs args) => Refresh(_decimalSeparator);

    private IReadOnlyDictionary<string, string> GetReplacements()
        => Replacements.Where(entry => entry.Enabled).ToDictionary(entry => entry.Original, entry => entry.Replacement);

    public FieldTransform ToTransform()
        => new(Field.Key, IsCategorical ? FieldEncoding.OneHot : FieldEncoding.Numeric, GetReplacements());
}
