using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;

using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

using LucidTensor.Core;
using LucidTensor.UI.Models;
using LucidTensor.UI.Data;

namespace LucidTensor.UI.Construction;

public partial class NetworkConstructionViewModel : ObservableObject
{
    private NetworkGraph Graph => Workspace.Graph;
    public NetworkWorkspace Workspace { get; }
    public DatasetViewModel Data { get; }
    public NetworkNodeEditorViewModel Editor { get; } = new();
    public OperationSettingsViewModel OperationSettings { get; } = new();
    private bool _editing;
    public ObservableCollection<NetworkNodeViewModel> Nodes { get; } = [];
    public IReadOnlyList<OperationTool> OperationTools => NetworkTools.Operations;
    public IReadOnlyList<TensorRole> TensorRoles => NetworkTools.Roles;
    public IReadOnlyList<TensorInitializer> Initializers => NetworkTools.Initializers;
    public event EventHandler? SceneChanged;

    [ObservableProperty]
    public partial NetworkNodeViewModel? SelectedNode { get; set; }

    [ObservableProperty]
    public partial string TensorName { get; set; } = "";

    [ObservableProperty]
    public partial string OperationName { get; set; } = "";

    [ObservableProperty]
    public partial string ShapeText { get; set; } = "";

    [ObservableProperty]
    public partial string ValuesText { get; set; } = "0.1";

    [ObservableProperty]
    public partial TensorRole SelectedRole { get; set; } = NetworkTools.Roles[0];

    [ObservableProperty]
    public partial TensorInitializer SelectedInitializer { get; set; } = NetworkTools.RepeatValue;

    [ObservableProperty]
    public partial OperationTool SelectedOperation { get; set; } = NetworkTools.Operations[0];

    [ObservableProperty]
    public partial NetworkNodeViewModel? FirstOperand { get; set; }

    [ObservableProperty]
    public partial NetworkNodeViewModel? SecondOperand { get; set; }

    [ObservableProperty]
    public partial string LearningRate { get; set; } = "0.001";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(StatusMessage), nameof(HasStatusMessage), nameof(ShowReadyMessage))]
    public partial string Message { get; private set; } = "";

    public string StatusMessage => Message.Length > 0 ? Message : Data.Message;
    public bool HasStatusMessage => StatusMessage.Length > 0;
    public bool ShowReadyMessage => !HasConfigurationIssues && !HasStatusMessage && !Data.IsBusy;
    public IReadOnlyList<ConfigurationIssue> ConfigurationIssues
    {
        get
        {
            var issues = Data.ConfigurationIssues.ToList();

            if (!TryLearningRate(out _))
                issues.Add(new("A taxa de aprendizagem deve ser um número finito maior que zero."));

            try
            {
                Workspace.OptimizerSettings.Read();
            }
            catch (ArgumentException exception)
            {
                issues.Add(new(exception.Message));
            }

            return issues;
        }
    }
    public bool HasConfigurationIssues => ConfigurationIssues.Count > 0;
    public string ConfigurationSummary => $"Pendências da configuração ({ConfigurationIssues.Count})";

    [ObservableProperty]
    public partial bool ShowConfigurationIssues { get; set; } = true;

    [ObservableProperty]
    public partial string DataMessage { get; private set; } = "Escolha a saída e valide a rede para conferir os formatos dos dados.";

    [ObservableProperty]
    public partial int ToolTab { get; set; }

    [ObservableProperty]
    public partial bool IsToolsOpen { get; set; } = true;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ScaledWidth), nameof(ScaledHeight))]
    public partial double Zoom { get; set; } = .7;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ScaledWidth))]
    public partial double CanvasWidth { get; private set; } = 1200;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ScaledHeight))]
    public partial double CanvasHeight { get; private set; } = 760;

    public double ScaledWidth => CanvasWidth * Zoom;
    public double ScaledHeight => CanvasHeight * Zoom;
    public bool HasSelection => SelectedNode is not null;
    public string SelectedKindText => SelectedNode?.KindText ?? "";
    public string OutputActionText => SelectedNode?.IsOutput == true ? "Remover das saídas" : "Adicionar às saídas";
    public bool HasSecondOperand => SelectedOperation.InputCount == 2;
    public bool NeedsValues => SelectedRole.Kind != NetworkNodeKind.Input && SelectedInitializer.NeedsValues;
    public bool NeedsInitializer => SelectedRole.Kind != NetworkNodeKind.Input;
    public bool SelectionIsOperation => SelectedNode?.IsOperation == true;
    public bool SelectionIsTensor => SelectedNode is { IsOperation: false };
    public bool SelectionHasValues => SelectedNode?.IsValue == true;
    public string RemoveHint => SelectedNode is null ? "Selecione um nó."
        : CanRemove ? "Remover o nó selecionado."
        : "Desconecte este nó das operações que o utilizam antes de removê-lo.";

    public NetworkConstructionViewModel(NetworkWorkspace workspace, DatasetViewModel? data = null)
    {
        Workspace = workspace;
        Data = data ?? new DatasetViewModel(workspace);
        LearningRate = workspace.LearningRate.ToString(CultureInfo.InvariantCulture);
        Workspace.PropertyChanged += OnWorkspaceChanged;
        Workspace.OptimizerSettings.PropertyChanged += (_, _) =>
        {
            Message = "";
            NotifyConfigurationChanged();
        };
        Data.PropertyChanged += OnDataChanged;
        RefreshGraph();
        Organize();
    }

    private void OnDataChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName == nameof(DatasetViewModel.IsBusy))
        {
            ApplyCommand.NotifyCanExecuteChanged();
            OnPropertyChanged(nameof(ShowReadyMessage));
        }

        if (args.PropertyName == nameof(DatasetViewModel.Message))
        {
            Message = "";
            OnPropertyChanged(nameof(StatusMessage));
            OnPropertyChanged(nameof(HasStatusMessage));
            OnPropertyChanged(nameof(ShowReadyMessage));
        }

        if (args.PropertyName == nameof(DatasetViewModel.ConfigurationIssues))
            NotifyConfigurationChanged();
    }

    partial void OnLearningRateChanged(string value)
    {
        Message = "";
        Data?.ReportMessage("");
        NotifyConfigurationChanged();
    }

    private void NotifyConfigurationChanged()
    {
        OnPropertyChanged(nameof(ConfigurationIssues));
        OnPropertyChanged(nameof(HasConfigurationIssues));
        OnPropertyChanged(nameof(ConfigurationSummary));
        OnPropertyChanged(nameof(ShowReadyMessage));
    }

    private void OnWorkspaceChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName == nameof(NetworkWorkspace.Graph))
        {
            SelectedNode = null;
            RefreshGraph();
            Organize();
        }

        if (args.PropertyName == nameof(NetworkWorkspace.GraphRevision) && !_editing)
            RefreshGraph();

        if (args.PropertyName == nameof(NetworkWorkspace.LearningRate))
            LearningRate = Workspace.LearningRate.ToString(CultureInfo.InvariantCulture);

        if (args.PropertyName is nameof(NetworkWorkspace.IsTraining) or nameof(NetworkWorkspace.IsEvaluating) or nameof(NetworkWorkspace.Session))
            ApplyCommand.NotifyCanExecuteChanged();
    }

    partial void OnSelectedNodeChanged(NetworkNodeViewModel? value)
    {
        foreach (var node in Nodes)
            node.IsSelected = node == value;

        Editor.Load(value, Nodes);

        if (value is not null)
            ToolTab = 2;

        foreach (var property in new[] { nameof(HasSelection), nameof(SelectedKindText), nameof(OutputActionText), nameof(SelectionIsOperation), nameof(SelectionIsTensor), nameof(SelectionHasValues), nameof(RemoveHint) })
            OnPropertyChanged(property);

        SaveNodeCommand.NotifyCanExecuteChanged();
        SetOutputCommand.NotifyCanExecuteChanged();
        RemoveCommand.NotifyCanExecuteChanged();
        SceneChanged?.Invoke(this, EventArgs.Empty);
    }

    partial void OnSelectedOperationChanged(OperationTool value)
    {
        OnPropertyChanged(nameof(HasSecondOperand));
        OperationSettings.Operation = value.Operation;
    }
    partial void OnSelectedRoleChanged(TensorRole value)
    {
        OnPropertyChanged(nameof(NeedsValues));
        OnPropertyChanged(nameof(NeedsInitializer));
    }
    public string InitializerHelp => SelectedInitializer.Description;
    public string InitialValuesLabel => SelectedInitializer.ValuesLabel;

    partial void OnSelectedInitializerChanged(TensorInitializer value)
    {
        OnPropertyChanged(nameof(NeedsValues));
        OnPropertyChanged(nameof(InitializerHelp));
        OnPropertyChanged(nameof(InitialValuesLabel));
    }

    [RelayCommand]
    private void AddTensor() => Edit(() =>
    {
        var name = string.IsNullOrWhiteSpace(TensorName) ? $"{SelectedRole.Name} {Nodes.Count + 1}" : TensorName.Trim();
        var node = SelectedRole.Kind == NetworkNodeKind.Input
            ? Graph.AddInput(name, TensorDraft.ParseShape(ShapeText))
            : AddValue(name);
        RefreshGraph(node.Id);
    });

    private NetworkNode AddValue(string name)
    {
        var tensor = TensorDraft.Create(ShapeText, ValuesText, SelectedInitializer);

        return SelectedRole.Kind == NetworkNodeKind.Parameter
            ? Graph.AddParameter(name, tensor)
            : Graph.AddConstant(name, tensor);
    }

    [RelayCommand]
    private void AddOperation() => Edit(() =>
    {
        var inputs = GetOperands(FirstOperand, SecondOperand, SelectedOperation.InputCount);
        var name = string.IsNullOrWhiteSpace(OperationName) ? SelectedOperation.Name : OperationName.Trim();
        var options = OperationSettings.Read();
        var node = Graph.AddOperation(name, SelectedOperation.Operation, inputs);
        node = Graph.SetOperationOptions(node, options);
        RefreshGraph(node.Id);
    });

    private static NetworkNode[] GetOperands(NetworkNodeViewModel? first, NetworkNodeViewModel? second, int inputCount)
    {
        if (first is null || inputCount == 2 && second is null)
            throw new ArgumentException("Selecione as entradas da operação, na ordem indicada.");

        return inputCount == 2 ? [first.Definition, second!.Definition] : [first.Definition];
    }

    [RelayCommand(CanExecute = nameof(HasSelection))]
    private void SaveNode() => Edit(() =>
    {
        var node = SelectedNode!.Definition;

        if (string.IsNullOrWhiteSpace(Editor.Name))
            throw new ArgumentException("Informe o nome do nó.");

        // Parse everything first: an invalid field must not leave a partially edited node.
        var shape = node.Kind == NetworkNodeKind.Input ? TensorDraft.ParseShape(Editor.ShapeText) : null;
        var tensor = node.Kind is NetworkNodeKind.Parameter or NetworkNodeKind.Constant
            ? TensorDraft.Create(Editor.ShapeText, Editor.ValuesText, NetworkTools.ElementValues) : null;
        var inputs = node.Kind == NetworkNodeKind.Operation
            ? GetOperands(Editor.FirstOperand, Editor.SecondOperand, Editor.Operation.InputCount) : null;

        var options = node.Kind == NetworkNodeKind.Operation ? Editor.Settings.Read() : null;
        node = Graph.RenameNode(node, Editor.Name.Trim());

        if (shape is not null)
            Graph.SetInputShape(node, shape);

        if (tensor is not null)
            Graph.SetValue(node, tensor);

        if (inputs is not null)
        {
            node = Graph.SetOperation(node, Editor.Operation.Operation);
            node = Graph.SetOperationOptions(node, options!);
            Graph.SetInputs(node, inputs);
        }

        RefreshGraph(node.Id);
    });

    [RelayCommand(CanExecute = nameof(HasSelection))]
    private void SetOutput() => Edit(() =>
    {
        var node = SelectedNode!.Definition;

        if (Graph.OutputIds.Contains(node.Id))
            Graph.RemoveOutput(node);
        else
            Graph.AddOutput(node);

        RefreshGraph();
    });

    private bool CanRemove => SelectedNode is not null && Graph.Nodes.All(node => !node.Inputs.Contains(SelectedNode.Id));

    [RelayCommand(CanExecute = nameof(CanRemove))]
    private void Remove() => Edit(() =>
    {
        Graph.RemoveNode(SelectedNode!.Definition);
        SelectedNode = null;
        RefreshGraph();
    });

    [RelayCommand]
    private void NewGraph()
    {
        Workspace.StartNewGraph();
        FirstOperand = SecondOperand = null;
        TensorName = OperationName = ShapeText = "";
        ValuesText = "0.1";
        SelectedRole = TensorRoles.First(role => role.Kind == NetworkNodeKind.Input);
        SelectedInitializer = NetworkTools.RepeatValue;
        SelectedOperation = OperationTools[0];
        Message = "Rascunho vazio. Adicione a entrada, os parâmetros e as operações; depois escolha a saída.";
        ToolTab = 0;
    }

    [RelayCommand]
    private void Validate()
    {
        RefreshGraph();
        Data.ValidateConfiguration();
        ShowConfigurationIssues = HasConfigurationIssues;
        Data.ReportMessage("");
        Message = "";
    }

    private bool CanApply => !Workspace.IsTraining && !Workspace.IsEvaluating && !Data.IsBusy;

    [RelayCommand(CanExecute = nameof(CanApply))]
    private async Task Apply()
    {
        Message = "";
        Data.ValidateConfiguration();

        if (HasConfigurationIssues)
        {
            Data.ReportMessage("");
            ShowConfigurationIssues = true;

            return;
        }

        TryLearningRate(out var rate);
        await Data.ApplyAsync(rate);

        if (HasConfigurationIssues)
            ShowConfigurationIssues = true;
    }

    private bool TryLearningRate(out float rate)
        => float.TryParse(LearningRate.Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out rate)
            && float.IsFinite(rate) && rate > 0;

    [RelayCommand]
    private void Organize()
    {
        NetworkDraftLayout.Arrange(Nodes);
        UpdateScene();
    }

    private void Edit(Action edit)
    {
        Message = "";

        try
        {
            _editing = true;
            edit();
            Workspace.NotifyGraphEdited();
        }
        catch (ArgumentException exception)
        {
            Message = exception.Message;
        }
        catch (InvalidOperationException exception)
        {
            Debug.WriteLine(exception);
            Message = "Não foi possível concluir a alteração. Confira as conexões e interrompa o treinamento antes de aplicar a rede.";
        }
        finally
        {
            _editing = false;
        }
    }

    private void RefreshGraph(Guid? select = null)
    {
        var ids = Graph.Nodes.Select(node => node.Id).ToHashSet();

        foreach (var removed in Nodes.Where(node => !ids.Contains(node.Id)).ToArray())
        {
            removed.PropertyChanged -= OnNodeChanged;
            Nodes.Remove(removed);
        }

        foreach (var definition in Graph.Nodes)
            if (Nodes.All(node => node.Id != definition.Id))
            {
                var node = new NetworkNodeViewModel(definition) { X = 48 + Nodes.Count % 3 * 280, Y = 48 + Nodes.Count / 3 * 180 };
                node.PropertyChanged += OnNodeChanged;
                Nodes.Add(node);
            }

        Network? preview = null;

        try
        {
            preview = Graph.Build();
        }
        catch (InvalidOperationException exception)
        {
            Debug.WriteLine(exception);
        }

        DataMessage = preview is null
            ? "Valide a estrutura para conferir o formato dos dados de entrada e dos valores esperados."
            : string.Join(" · ", preview.Inputs.Select(node => $"Entrada {node.Name}: {Format(preview.GetShape(node.Id))}")
                .Concat(preview.Outputs.Select(node => $"Alvo {node.Name}: {Format(preview.GetShape(node.Id))}")));

        foreach (var node in Nodes)
            node.Refresh(Graph.Nodes.First(definition => definition.Id == node.Id), preview?.GetShape(node.Id), Graph.OutputIds.Contains(node.Id));

        if (select is { } selectedId)
            SelectedNode = Nodes.First(node => node.Id == selectedId);
        else if (SelectedNode is not null)
            OnSelectedNodeChanged(SelectedNode);

        if (FirstOperand is not null && !Nodes.Contains(FirstOperand))
            FirstOperand = null;

        if (SecondOperand is not null && !Nodes.Contains(SecondOperand))
            SecondOperand = null;

        ApplyCommand.NotifyCanExecuteChanged();
        RemoveCommand.NotifyCanExecuteChanged();
        OnPropertyChanged(nameof(RemoveHint));
        UpdateScene();
    }

    private static string Format(IReadOnlyList<int> shape) => shape.Count == 0 ? "escalar" : string.Join(" × ", shape);
    private void OnNodeChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName is nameof(NetworkNodeViewModel.X) or nameof(NetworkNodeViewModel.Y))
            UpdateScene();
    }

    private void UpdateScene()
    {
        CanvasWidth = Math.Max(1200, Nodes.Select(node => node.X + node.Width + 80).DefaultIfEmpty(0).Max());
        CanvasHeight = Math.Max(760, Nodes.Select(node => node.Y + node.Height + 80).DefaultIfEmpty(0).Max());
        SceneChanged?.Invoke(this, EventArgs.Empty);
    }
}
