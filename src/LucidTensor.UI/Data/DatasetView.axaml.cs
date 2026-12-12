using System.Diagnostics;

using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;

namespace LucidTensor.UI.Data;

public partial class DatasetView : UserControl
{
    public DatasetView() => InitializeComponent();

    private async void OpenFile(object? sender, RoutedEventArgs args)
    {
        if (DataContext is not DatasetViewModel model)
            return;

        var storage = TopLevel.GetTopLevel(this)?.StorageProvider;

        if (storage?.CanOpen != true)
        {
            model.ReportMessage("A seleção de arquivos não está disponível neste ambiente. Você pode usar um link direto.");

            return;
        }

        try
        {
            var files = await storage.OpenFilePickerAsync(new FilePickerOpenOptions
            {
                Title = "Importar dados",
                AllowMultiple = false,
                FileTypeFilter = [new FilePickerFileType("CSV ou JSON") { Patterns = ["*.csv", "*.json", "*.txt"] }, FilePickerFileTypes.All]
            });

            if (files.Count == 0)
                return;

            using var file = files[0];
            model.SelectedFormat = file.Name.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? "JSON" : "CSV";
            await model.LoadAsync(new StorageFileSource(file));
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or NotSupportedException)
        {
            Debug.WriteLine(exception);
            model.ReportMessage("Não foi possível abrir o arquivo selecionado.");
        }
    }

    private void FieldUp(object? sender, RoutedEventArgs args)
    {
        if (DataContext is DatasetViewModel model && sender is Button { DataContext: FieldSelectionViewModel field })
            model.SelectedBinding?.MoveUpCommand.Execute(field);
    }

    private void FieldDown(object? sender, RoutedEventArgs args)
    {
        if (DataContext is DatasetViewModel model && sender is Button { DataContext: FieldSelectionViewModel field })
            model.SelectedBinding?.MoveDownCommand.Execute(field);
    }
}
