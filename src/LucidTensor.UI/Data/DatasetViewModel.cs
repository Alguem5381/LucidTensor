using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

using LucidTensor.Core;
using LucidTensor.IO.Datasets;
using LucidTensor.IO.Sources;
using LucidTensor.UI.Models;
using LucidTensor.UI.Examples;
using LucidTensor.UI.Training;
using LucidTensor.UI.Construction;

namespace LucidTensor.UI.Data;

public partial class DatasetViewModel : ObservableObject
{
    private DatasetTable? _table;
    private CancellationTokenSource? _cancellation;
    private int _previewIndex;
    private Network? _draftNetwork;
    private ConfigurationIssue? _networkIssue;
    private bool _updatingBindings;
    public IReadOnlyList<ConfigurationIssue> ConfigurationIssues { get; private set; } = [];
    public bool HasConfigurationIssues => ConfigurationIssues.Count > 0;
    public ObservableCollection<FieldSelectionViewModel> StarterFeatures { get; } = [];

    [ObservableProperty]
    public partial FieldSettingsViewModel? StarterTarget { get; set; }

    public string SourceLabel { get; private set; } = "";
    public IReadOnlyList<DatasetIssue> Issues { get; private set; } = [];
    public bool HasIssues => Issues.Count > 0;
    public NetworkWorkspace Workspace { get; }
    public event EventHandler<int>? ExampleOpened;
    public IReadOnlyList<string> Formats { get; } = ["CSV", "JSON"];
    public IReadOnlyList<string> DecimalSeparators { get; } = [".", ","];
    public IReadOnlyList<CsvSeparator> Separators { get; } = [new("Vírgula", ','), new("Ponto e vírgula", ';'), new("Tabulação", '\t')];
    public ObservableCollection<FieldSettingsViewModel> Fields { get; } = [];
    public ObservableCollection<TensorDataBindingViewModel> Bindings { get; } = [];
    public IReadOnlyList<TensorDataBindingViewModel> OutputBindings => Bindings.Where(binding => binding.IsTarget).ToArray();
    public IReadOnlyList<PreviewValue> PreviewValues { get; private set; } = [];

    [ObservableProperty]
    public partial string Url { get; set; } = "";

    [ObservableProperty]
    public partial string Name { get; set; } = "";

    [ObservableProperty]
    public partial string SelectedFormat { get; set; } = "CSV";

    [ObservableProperty]
    public partial CsvSeparator SelectedSeparator { get; set; }

    [ObservableProperty]
    public partial bool HasHeader { get; set; } = true;

    [ObservableProperty]
    public partial string RecordsPointer { get; set; } = "";

    [ObservableProperty]
    public partial string DecimalSeparator { get; set; } = ".";

    [ObservableProperty]
    public partial bool SkipMissingRows { get; set; }

    [ObservableProperty]
    public partial bool SkipInvalidRows { get; set; }

    [ObservableProperty]
    public partial string ValidationPercent { get; set; } = "20";

    [ObservableProperty]
    public partial string TestPercent { get; set; } = "20";

    [ObservableProperty]
    public partial string SplitSeed { get; set; } = "42";

    [ObservableProperty]
    public partial bool Stratify { get; set; }

    [ObservableProperty]
    public partial FieldSettingsViewModel? StratificationField { get; set; }

    public IReadOnlyList<FieldSettingsViewModel> StratificationFields => Fields.Where(item => item.IsCategorical).ToArray();

    [ObservableProperty]
    public partial bool IsBusy { get; private set; }

    [ObservableProperty]
    public partial string Message { get; private set; } = "";

    [ObservableProperty]
    public partial TensorDataBindingViewModel? SelectedBinding { get; set; }

    [ObservableProperty]
    public partial FieldSettingsViewModel? SelectedField { get; set; }

    public bool IsCsv => SelectedFormat == "CSV";
    public bool IsJson => !IsCsv;
    public bool HasPreview => _table is not null;
    public bool HasBinding => SelectedBinding is not null;
    public string BindingSelectionSummary => SelectedBinding?.SelectionSummary ?? "Selecione um tensor.";
    public string BindingShapeText => SelectedBinding?.ShapeText ?? "Selecione um tensor da rede.";
    public IEnumerable<FieldSelectionViewModel> BindingFields => SelectedBinding?.Fields ?? Enumerable.Empty<FieldSelectionViewModel>();
    public bool HasField => SelectedField is not null;
    public bool CanSetInputShape => SelectedBinding is { IsTarget: false } && !IsBusy;
    public bool CanEdit => !IsBusy && !Workspace.IsTraining && !Workspace.IsEvaluating;
    public string PreviewCaption => _table is null
        ? "Sem dados importados"
        : $"Amostra {_previewIndex + 1} de {_table.Rows.Count} · {_table.Fields.Count} campos";

    public DatasetViewModel(NetworkWorkspace workspace)
    {
        Workspace = workspace;
        SelectedSeparator = Separators[0];
        Workspace.PropertyChanged += OnWorkspaceChanged;
        SyncBindings();
    }

    partial void OnSelectedFormatChanged(string value)
    {
        OnPropertyChanged(nameof(IsCsv));
        OnPropertyChanged(nameof(IsJson));
    }
    partial void OnSelectedBindingChanged(TensorDataBindingViewModel? value)
    {
        OnPropertyChanged(nameof(HasBinding));
        OnPropertyChanged(nameof(BindingShapeText));
        OnPropertyChanged(nameof(BindingFields));
        OnPropertyChanged(nameof(CanSetInputShape));
        OnPropertyChanged(nameof(BindingSelectionSummary));
    }
    partial void OnSelectedFieldChanged(FieldSettingsViewModel? value) => OnPropertyChanged(nameof(HasField));
    partial void OnIsBusyChanged(bool value)
    {
        foreach (var property in new[] { nameof(CanEdit), nameof(CanSetInputShape) })
            OnPropertyChanged(property);

        LoadUrlCommand.NotifyCanExecuteChanged();
        OpenIrisExampleCommand.NotifyCanExecuteChanged();
        CreateStarterNetworkCommand.NotifyCanExecuteChanged();
    }

    private void OnWorkspaceChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName is nameof(NetworkWorkspace.Graph) or nameof(NetworkWorkspace.GraphRevision) or nameof(NetworkWorkspace.Session))
            SyncBindings();

        OnPropertyChanged(nameof(CanEdit));
        OpenIrisExampleCommand.NotifyCanExecuteChanged();
        CreateStarterNetworkCommand.NotifyCanExecuteChanged();
    }

    partial void OnSkipMissingRowsChanged(bool value) => RefreshValidation();
    partial void OnSkipInvalidRowsChanged(bool value) => RefreshValidation();
    partial void OnValidationPercentChanged(string value) => RefreshValidation();
    partial void OnTestPercentChanged(string value) => RefreshValidation();
    partial void OnSplitSeedChanged(string value) => RefreshValidation();
    partial void OnStratifyChanged(bool value) => RefreshValidation();
    partial void OnStratificationFieldChanged(FieldSettingsViewModel? value) => RefreshValidation();

    partial void OnDecimalSeparatorChanged(string value)
    {
        foreach (var field in Fields)
            field.Refresh(value == "," ? ',' : '.');

        RefreshValidation();
    }

    partial void OnStarterTargetChanged(FieldSettingsViewModel? value)
    {
        foreach (var feature in StarterFeatures)
        {
            feature.IsAvailable = feature.Settings != value;

            if (!feature.IsAvailable)
                feature.IsSelected = false;
        }
    }

    [RelayCommand(CanExecute = nameof(CanEdit))]
    private async Task OpenIrisExample()
    {
        if (!CanEdit)
            return;

        await RunAsync(async token =>
        {
            var (table, example) = await Task.Run(async () =>
            {
                var source = new HttpDataSource(new Uri(IrisExample.DataUrl));
                var table = await DatasetReader.ReadAsync(source, new CsvDatasetFormat(), cancellationToken: token);

                return (table, new IrisExample(table, token));
            }, token);
            token.ThrowIfCancellationRequested();

            if (Workspace.IsTraining || Workspace.IsEvaluating)
                throw new InvalidOperationException("Stop training before opening an example.");

            Url = IrisExample.DataUrl;
            SelectedFormat = "CSV";
            HasHeader = true;
            SelectedSeparator = Separators[0];
            DecimalSeparator = ".";
            RecordsPointer = "";
            SkipMissingRows = SkipInvalidRows = false;
            PresentTable(table, IrisExample.DataUrl);
            Name = example.Dataset.Name;
            var split = example.Dataset.SplitOptions;
            ValidationPercent = (split.ValidationFraction * 100).ToString(CultureInfo.InvariantCulture);
            TestPercent = (split.TestFraction * 100).ToString(CultureInfo.InvariantCulture);
            SplitSeed = split.Seed.ToString(CultureInfo.InvariantCulture);
            StratificationField = Fields.First(field => field.Field.Key == split.StratifyFieldKey);
            Stratify = true;
            Workspace.OptimizerSettings.Apply(IrisExample.Optimizer);
            Workspace.ReplaceDraft(example.Graph);

            foreach (var binding in Bindings)
            {
                var mapping = (binding.IsTarget ? example.Targets : example.Inputs)
                    .First(mapping => mapping.NodeId == binding.NodeId);

                foreach (var field in binding.Fields)
                    field.IsSelected = mapping.Fields.Contains(field.Settings.Field.Key);

                for (var index = 0; index < mapping.Fields.Count; index++)
                {
                    var field = binding.Fields.First(field => field.Settings.Field.Key == mapping.Fields[index]);
                    binding.Fields.Move(binding.Fields.IndexOf(field), index);
                }

                if (binding.IsTarget)
                    binding.SelectedLoss = TrainingChoices.Losses.First(choice => choice.Kind == example.Losses[binding.NodeId].Kind);
            }

            Workspace.ApplyNetworkAndData(example.Network, example.Dataset, IrisExample.LearningRate, example.Losses);
            SetIssues(example.Dataset.Issues);
            ExampleOpened?.Invoke(this, IrisExample.Epochs);
            Message = $"Exemplo Iris pronto · {example.Dataset.Training.Count} treino · {example.Dataset.Validation.Count} validação · {example.Dataset.Test.Count} teste. Abra Treinamento e clique em Treinar.";
        }, TimeSpan.FromSeconds(45));
    }

    [RelayCommand(CanExecute = nameof(CanEdit))]
    private async Task LoadUrl()
    {
        if (!Uri.TryCreate(Url.Trim(), UriKind.Absolute, out var address) || address.Scheme is not ("http" or "https"))
        {
            Message = "Informe um link HTTP ou HTTPS direto para os dados.";

            return;
        }

        await LoadAsync(new HttpDataSource(address));
    }

    public async Task LoadAsync(IDataSource source)
    {
        if (IsBusy)
            return;

        var format = IsCsv ? (IDatasetFormat)new CsvDatasetFormat(SelectedSeparator.Value, HasHeader)
            : new JsonDatasetFormat(RecordsPointer.Trim());
        var options = new DatasetReadOptions(SkipInvalidRows: SkipInvalidRows);
        await RunAsync(async token =>
        {
            var table = await Task.Run(() => DatasetReader.ReadAsync(source, format, options, token), token);
            token.ThrowIfCancellationRequested();
            PresentTable(table, source.Name);
            Message = $"{table.Rows.Count} registros lidos. Configure os campos de cada tensor e o tratamento dos valores. " +
                      (table.Issues.Count > 0 ? $"{table.Issues.Count} registros inválidos foram descartados durante a leitura." : "");
        }, source is HttpDataSource ? TimeSpan.FromSeconds(45) : null);
    }

    private void PresentTable(DatasetTable table, string sourceName)
    {
        _table = table;
        SourceLabel = sourceName;
        OnPropertyChanged(nameof(SourceLabel));
        SetIssues(table.Issues);

        foreach (var field in Fields)
            field.PropertyChanged -= OnFieldChanged;

        Fields.Clear();
        foreach (var (field, index) in table.Fields.Select((field, index) => (field, index)))
        {
            var settings = new FieldSettingsViewModel(field, index, table, DecimalSeparator == "," ? ',' : '.');
            settings.PropertyChanged += OnFieldChanged;
            Fields.Add(settings);
        }
        StarterFeatures.Clear();
        StarterTarget = Fields.LastOrDefault(field => field.IsCategorical) ?? Fields.LastOrDefault();
        StratificationField = StarterTarget?.IsCategorical == true ? StarterTarget : null;
        Stratify = StratificationField is not null;
        OnPropertyChanged(nameof(StratificationFields));

        foreach (var settings in Fields)
            StarterFeatures.Add(new FieldSelectionViewModel(settings)
            {
                IsAvailable = settings != StarterTarget,
                IsSelected = settings != StarterTarget && !settings.IsCategorical
            });

        Name = Uri.TryCreate(sourceName, UriKind.Absolute, out var uri) && uri.Scheme is "http" or "https"
            ? Path.GetFileName(uri.LocalPath) : sourceName;
        _previewIndex = 0;
        SyncBindings(reset: true);
        SelectedField = StarterTarget ?? Fields.FirstOrDefault();
        ShowPreview();
        OnPropertyChanged(nameof(HasPreview));
    }

    public async Task ApplyAsync(float learningRate)
    {
        RefreshValidation();

        if (HasConfigurationIssues)
            return;

        if (_table is null || _draftNetwork is null || !CanEdit)
            return;

        var network = Workspace.Network.GraphId == _draftNetwork.GraphId && Workspace.Network.Version == _draftNetwork.Version
            ? Workspace.Network : _draftNetwork;
        var inputs = Bindings.Where(binding => !binding.IsTarget).Select(binding => binding.ToMapping()).ToArray();
        var targets = Bindings.Where(binding => binding.IsTarget).Select(binding => binding.ToMapping()).ToArray();
        var rules = Fields.Select(field => field.ToTransform()).ToArray();
        var options = new DatasetMappingOptions(SkipMissingRows, SkipInvalidRows, DecimalSeparator == "," ? ',' : '.');
        var outputLosses = Bindings.Where(binding => binding.IsTarget).ToDictionary(binding => binding.NodeId, binding => binding.ReadLoss());
        var table = _table;
        var name = Name;
        var split = GetSplitOptions();
        var tasks = Bindings.Where(binding => binding.IsTarget).Select(binding => binding.ToPredictionTask()).ToArray();
        await RunAsync(async token =>
        {
            var dataset = await Task.Run(() =>
            {
                var mapped = DatasetMapper.Map(name, table, inputs, targets, network, rules, options, token, split, tasks);

                using (Autograd.NoGrad())
                    foreach (var example in mapped.Examples)
                        foreach (var (id, loss) in outputLosses)
                        {
                            token.ThrowIfCancellationRequested();
                            var target = example.Targets[id];

                            try
                            {
                                loss.Evaluate(new Tensor(target.Shape.ToArray(), new float[target.Length]), target);
                            }
                            catch (ArgumentException)
                            {
                                var output = network.Outputs.First(node => node.Id == id);
                                throw new FormatException($"{output.Name}: os alvos não correspondem à função de erro. A entropia binária exige valores entre 0 e 1; a multiclasse exige probabilidades que somem 1 na dimensão escolhida.");
                            }
                        }

                return mapped;
            }, token);
            token.ThrowIfCancellationRequested();

            Workspace.ApplyNetworkAndData(network, dataset, learningRate, outputLosses);
            SetIssues(dataset.Issues);
            Message = $"Aplicado · {dataset.Training.Count} treino · {dataset.Validation.Count} validação · {dataset.Test.Count} teste · {dataset.Issues.Count} descartadas.";
        }, applying: true);
    }

    private bool CanCreateStarterNetwork => HasPreview && CanEdit;

    [RelayCommand(CanExecute = nameof(CanCreateStarterNetwork))]
    private void CreateStarterNetwork()
    {
        var features = StarterFeatures.Where(feature => feature.IsSelected && feature.Settings != StarterTarget).ToArray();

        if (StarterTarget is null || features.Length == 0)
        {
            Message = "Escolha o campo a prever e pelo menos um campo de entrada.";

            return;
        }

        var inputCount = features.Sum(feature => feature.Settings.ElementCount);
        var outputCount = StarterTarget.ElementCount;

        if ((long)inputCount * outputCount > 1_000_000 || inputCount == 0 || outputCount == 0 || outputCount > 256)
        {
            Message = "A seleção produz uma rede grande demais. Reduza os campos ou agrupe as categorias.";

            return;
        }

        var graph = new NetworkGraph();
        var input = graph.AddInput("Características", 1, inputCount);
        var scale = .1f / MathF.Sqrt(inputCount);
        var values = Enumerable.Range(0, inputCount * outputCount)
            .Select(_ => (Random.Shared.NextSingle() * 2 - 1) * scale).ToArray();
        var weights = graph.AddParameter("Pesos", new Tensor([inputCount, outputCount], values));
        var bias = graph.AddParameter("Viés", new Tensor([1, outputCount], new float[outputCount]));
        var projection = graph.AddOperation("Projeção", NetworkOperation.MatMul, input, weights);
        var output = graph.AddOperation("Previsão", NetworkOperation.Add, projection, bias);
        graph.SetOutput(output);
        Workspace.ReplaceDraft(graph);
        var keys = features.Select(feature => feature.Settings.Field.Key).ToHashSet();

        foreach (var binding in Bindings)
            foreach (var selection in binding.Fields)
                selection.IsSelected = binding.IsTarget ? selection.Settings == StarterTarget : keys.Contains(selection.Settings.Field.Key);

        if (StarterTarget.IsCategorical)
            foreach (var binding in OutputBindings)
                binding.SelectedLoss = TrainingChoices.Losses.First(choice => choice.Kind == LossKind.CrossEntropyWithLogits);

        RefreshValidation();
        Message = $"Rede criada · {inputCount} características → {outputCount} valores previstos. Aplique para começar.";
    }

    private void OnFieldChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName == nameof(FieldSettingsViewModel.ElementCount))
            RefreshValidation();

        if (args.PropertyName == nameof(FieldSettingsViewModel.IsCategorical))
            OnPropertyChanged(nameof(StratificationFields));
    }

    private DatasetSplitOptions GetSplitOptions()
    {
        if (!double.TryParse(ValidationPercent.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out var validation) ||
            !double.TryParse(TestPercent.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out var test) ||
            !double.IsFinite(validation) || !double.IsFinite(test) || validation < 0 || test < 0 || validation + test >= 100)
            throw new FormatException("Em Dados, use porcentagens de validação e teste não negativas que somem menos de 100%.");

        if (!int.TryParse(SplitSeed, out var seed))
            throw new FormatException("Em Dados, informe um número inteiro para a semente da divisão.");

        if (Stratify && StratificationField?.IsCategorical != true)
            throw new FormatException("Escolha um campo categórico para estratificar.");

        return new DatasetSplitOptions(validation / 100, test / 100, seed,
            Stratify ? StratificationField!.Field.Key : null);
    }

    private void OnSelectionChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName == nameof(FieldSelectionViewModel.IsSelected))
            RefreshValidation();
    }

    private void OnBindingChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName is nameof(TensorDataBindingViewModel.SelectedLoss) or nameof(TensorDataBindingViewModel.HuberDelta)
            or nameof(TensorDataBindingViewModel.ClassAxis) or nameof(TensorDataBindingViewModel.Prediction))
            RefreshValidation();
    }

    private void OnFieldOrderChanged(object? sender, System.Collections.Specialized.NotifyCollectionChangedEventArgs args)
        => RefreshValidation();

    private void RefreshValidation()
    {
        if (_updatingBindings)
            return;

        Message = "";
        var issues = new List<ConfigurationIssue>();

        if (_table is null)
            issues.Add(new("Em Dados, carregue um arquivo CSV ou JSON na seção ‘Fonte dos dados’."));

        if (_networkIssue is { } networkIssue)
            issues.Add(networkIssue);

        try
        {
            GetSplitOptions();
        }
        catch (FormatException exception)
        {
            issues.Add(new(exception.Message));
        }

        if (_table is not null)
            foreach (var binding in Bindings)
            {
                if (binding.ElementCount == 0)
                    issues.Add(new($"{binding.Name}: selecione os campos que formam este tensor."));
                else if (binding.ExpectedCount is { } expected && binding.ElementCount != expected)
                    issues.Add(new($"{binding.Name}: os campos geram {binding.ElementCount} elementos, mas o formato exige {expected}. Ajuste a seleção ou o formato do nó."));

                if (binding.Fields.Any(selection => selection.IsSelected && selection.Settings.IsCategorical && selection.Settings.ElementCount > 256))
                    issues.Add(new($"{binding.Name}: há um campo com mais de 256 categorias. Agrupe seus valores ou escolha outro campo."));
            }

        foreach (var binding in OutputBindings)
            try
            {
                binding.ReadLoss();
            }
            catch (ArgumentException exception)
            {
                issues.Add(new(exception.Message));
            }

        SetConfigurationIssues(issues);
    }

    private void SetConfigurationIssues(IReadOnlyList<ConfigurationIssue> issues)
    {
        ConfigurationIssues = issues;

        foreach (var property in new[] { nameof(ConfigurationIssues), nameof(HasConfigurationIssues), nameof(BindingSelectionSummary) })
            OnPropertyChanged(property);
    }

    public void ValidateConfiguration() => RefreshValidation();

    [RelayCommand]
    private void SetInputShape()
    {
        if (SelectedBinding is not { IsTarget: false } binding)
            return;

        var count = binding.ElementCount;

        if (count == 0)
        {
            Message = "Selecione os campos que formarão o tensor de entrada.";

            return;
        }

        var node = Workspace.Graph.Nodes.First(node => node.Id == binding.NodeId);
        Workspace.Graph.SetInputShape(node, 1, count);
        Workspace.NotifyGraphEdited();
        Message = $"Entrada configurada como matriz 1 × {count}. Confira as operações conectadas e aplique a estrutura.";
    }

    [RelayCommand]
    private void Cancel() => _cancellation?.Cancel();

    [RelayCommand]
    private void PreviousSample()
    {
        if (_previewIndex > 0)
            _previewIndex--;

        ShowPreview();
    }

    [RelayCommand]
    private void NextSample()
    {
        if (_table is not null && _previewIndex + 1 < _table.Rows.Count)
            _previewIndex++;

        ShowPreview();
    }

    private void ShowPreview()
    {
        PreviewValues = _table is null ? [] : _table.Fields.Select((field, index) =>
            new PreviewValue(field.Name, _table.Rows[_previewIndex].Values[index] ?? "(ausente)")).ToArray();
        OnPropertyChanged(nameof(PreviewValues));
        OnPropertyChanged(nameof(PreviewCaption));
    }

    private void SyncBindings(bool reset = false)
    {
        _updatingBindings = true;
        Network? preview = null;
        _networkIssue = null;

        try
        {
            preview = Workspace.Graph.Build();
        }
        catch (InvalidOperationException exception)
        {
            _networkIssue = NetworkDraftValidation.Describe(exception);
        }

        _draftNetwork = preview;
        var nodes = Workspace.Graph.Nodes.Where(node => node.Kind == NetworkNodeKind.Input)
            .Select(node => (Node: node, Target: false))
            .Concat(Workspace.Graph.OutputIds.Select(id => (Node: Workspace.Graph.Nodes.First(node => node.Id == id), Target: true))).ToArray();
        var previousBindings = Bindings.ToArray();
        var existing = reset ? [] : previousBindings;
        var selectedId = SelectedBinding?.NodeId;
        var selectedTarget = SelectedBinding?.IsTarget;

        foreach (var binding in Bindings)
        {
            binding.PropertyChanged -= OnBindingChanged;
            binding.Fields.CollectionChanged -= OnFieldOrderChanged;

            foreach (var selection in binding.Fields)
                selection.PropertyChanged -= OnSelectionChanged;
        }

        Bindings.Clear();

        foreach (var (node, target) in nodes)
        {
            var binding = existing.FirstOrDefault(item => item.NodeId == node.Id && item.IsTarget == target)
                ?? new TensorDataBindingViewModel(node, target, Fields);

            if (reset && target && previousBindings.FirstOrDefault(item => item.IsTarget && item.NodeId == node.Id) is { } previous)
            {
                binding.SelectedLoss = previous.SelectedLoss;
                binding.HuberDelta = previous.HuberDelta;
                binding.ClassAxis = previous.ClassAxis;
                binding.Prediction = previous.Prediction;
            }

            binding.Update(node, preview?.GetShape(node.Id));
            Bindings.Add(binding);
            binding.PropertyChanged += OnBindingChanged;
            binding.Fields.CollectionChanged += OnFieldOrderChanged;

            foreach (var selection in binding.Fields)
                selection.PropertyChanged += OnSelectionChanged;
        }
        SelectedBinding = Bindings.FirstOrDefault(binding => binding.NodeId == selectedId && binding.IsTarget == selectedTarget)
            ?? Bindings.FirstOrDefault();
        OnPropertyChanged(nameof(BindingShapeText));
        OnPropertyChanged(nameof(BindingFields));
        OnPropertyChanged(nameof(OutputBindings));
        _updatingBindings = false;
        RefreshValidation();
    }

    public void ReportMessage(string message) => Message = message;
    private void SetIssues(IReadOnlyList<DatasetIssue> issues)
    {
        Issues = issues;
        OnPropertyChanged(nameof(Issues));
        OnPropertyChanged(nameof(HasIssues));
    }

    private async Task RunAsync(Func<CancellationToken, Task> work, TimeSpan? timeout = null, bool applying = false)
    {
        if (IsBusy)
            return;

        Message = "";
        IsBusy = true;
        using var cancellation = new CancellationTokenSource();
        _cancellation = cancellation;
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellation.Token);

        if (timeout is { } duration)
            deadline.CancelAfter(duration);

        try
        {
            await work(deadline.Token);
        }
        catch (OperationCanceledException)
        {
            Message = cancellation.IsCancellationRequested
                ? applying ? "Aplicação cancelada." : "Importação cancelada."
                : "O servidor demorou demais para responder.";
        }
        catch (HttpRequestException exception)
        {
            Debug.WriteLine(exception);
            Message = "Não foi possível baixar os dados. Confira o link, a conexão e a permissão de acesso do servidor.";
        }
        catch (JsonException exception)
        {
            Message = $"JSON inválido perto da linha {(exception.LineNumber ?? 0) + 1}. Confira a estrutura do arquivo.";
        }
        catch (FormatException exception)
        {
            if (applying)
            {
                Message = "";
                SetConfigurationIssues([.. ConfigurationIssues, new(exception.Message)]);
            }
            else
                Message = exception.Message;
        }
        catch (ArgumentException exception)
        {
            Message = exception.Message;
        }
        catch (InvalidOperationException exception)
        {
            Debug.WriteLine(exception);
            Message = "A estrutura mudou durante a configuração. Confira a rede e aplique novamente com o treinamento parado.";
        }
        catch (IOException exception)
        {
            Debug.WriteLine(exception);
            Message = "Não foi possível ler o arquivo selecionado.";
        }
        catch (UnauthorizedAccessException exception)
        {
            Debug.WriteLine(exception);
            Message = "O aplicativo não tem acesso a este arquivo.";
        }
        finally
        {
            _cancellation = null;
            IsBusy = false;
        }
    }
}
