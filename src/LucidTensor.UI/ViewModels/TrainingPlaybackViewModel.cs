using System.ComponentModel;
using System.Diagnostics;

using Avalonia;
using Avalonia.Threading;

using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

using LucidTensor.UI.Controls;
using LucidTensor.UI.Models;
using LucidTensor.UI.Playback.Graph;
using LucidTensor.UI.Playback.Layout;
using LucidTensor.UI.Playback.Operations;
using LucidTensor.UI.Playback.State;

namespace LucidTensor.UI.ViewModels;

public partial class TrainingPlaybackViewModel : ObservableObject
{
    private readonly OperationCatalog _operations;
    private readonly DispatcherTimer _timer = new(DispatcherPriority.Input, Dispatcher.UIThread) { Interval = TimeSpan.FromSeconds(2) };
    private readonly DispatcherTimer _revealTimer = new(DispatcherPriority.Input, Dispatcher.UIThread);
    private readonly DispatcherTimer _positionTimer = new(DispatcherPriority.Input, Dispatcher.UIThread) { Interval = PlaybackTiming.Camera };
    private bool _updateLayout;

    [ObservableProperty]
    public partial bool IsRepositioning { get; private set; }

    private PlaybackGraph _graph = new([], [], []);
    private PlaybackCursor _cursor = new([]);

    public NetworkWorkspace Workspace { get; }
    public IReadOnlyList<TensorViewModel> Tensors { get; private set; } = [];
    public IReadOnlyList<OperationViewModel> Operations { get; private set; } = [];
    public IReadOnlyList<PlaybackStep> Steps { get; private set; } = [];
    public bool HasSnapshot => Tensors.Count > 0;
    public bool IsEmpty => !HasSnapshot;

    public string EmptyMessage => !Workspace.HasExamples ? Workspace.DataCompatibilityMessage
        : !Workspace.HasTrainableParameters ? "Adicione parâmetros treináveis à rede para acompanhar o treinamento."
        : Workspace.LastStep is null
        ? "Execute uma passagem com os dados mapeados para acompanhar os cálculos."
        : "O último passo foi executado sem captura. Execute uma passagem para acompanhar os cálculos.";

    public PlaybackStep? ActiveStep => _cursor.Step;

    public string Summary { get; private set; } = "";

    public string PhaseLabel => ActiveStep?.Phase switch
    {
        PlaybackPhase.Loss => "Cálculo do erro",
        PlaybackPhase.Backward => "Retropropagação",
        PlaybackPhase.Update => "Atualização",
        _ => "Propagação"
    };

    public CalculationOverlayViewModel Calculation { get; } = new();

    public double CanvasWidth { get; private set; }
    public double CanvasHeight { get; private set; }
    public OperationViewModel? ActiveOperation => _cursor.Operation;
    public IReadOnlyList<GradientGoalViewModel> Goals { get; private set; } = [];

    [ObservableProperty]
    public partial GradientGoalViewModel? SelectedGoal { get; set; }

    [ObservableProperty]
    public partial double FrameDelaySeconds { get; set; } = 2;

    partial void OnFrameDelaySecondsChanged(double value)
        => _timer.Interval = TimeSpan.FromSeconds(Math.Clamp(value, .5, 5));

    public bool ShowGoalOverlay => ActiveStep?.Phase == PlaybackPhase.Backward && SelectedGoal is not null;

    partial void OnSelectedGoalChanged(GradientGoalViewModel? value)
    {
        OnPropertyChanged(nameof(ShowGoalOverlay));
        StateChanged?.Invoke(this, EventArgs.Empty);
    }

    [ObservableProperty]
    public partial bool ShowOverlay { get; set; } = true;

    partial void OnShowOverlayChanged(bool value)
    {
        OnPropertyChanged(nameof(IsOverlayHidden));
        FocusRequested?.Invoke(this, EventArgs.Empty);
    }

    public bool IsOverlayHidden => HasSnapshot && !ShowOverlay;
    public double SceneOpacity => IsChangingPass ? 0 : 1;
    public bool IsPlaybackReady => !IsChangingPass;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(SceneOpacity), nameof(IsPlaybackReady))]
    [NotifyCanExecuteChangedFor(nameof(ContinueTrainingCommand))]
    public partial bool IsChangingPass { get; private set; }

    [RelayCommand]
    private void ToggleOverlay() => ShowOverlay = !ShowOverlay;

    public AppIconKind NextOperationIcon => ActiveStep?.Phase == PlaybackPhase.Backward
        ? AppIconKind.ArrowRight : AppIconKind.ArrowDown;
    public AppIconKind PreviousOperationIcon => ActiveStep?.Phase == PlaybackPhase.Backward
        ? AppIconKind.ArrowLeft : AppIconKind.ArrowUp;
    public AppIconKind PlayIcon => IsPlaying ? AppIconKind.Pause : AppIconKind.Play;

    public int ActiveCell => _cursor.SelectedCell;
    public bool AnimatesCells => ActiveOperation?.CanAnimateCells == true;
    public bool IsAtEnd => _cursor.IsAtEnd;
    public string ContinueLabel => HasSnapshot ? "Continuar treinamento" : "Executar uma passagem";
    public bool HasTrainingMessage => TrainingMessage.Length > 0;

    [ObservableProperty, NotifyPropertyChangedFor(nameof(HasTrainingMessage))]
    public partial string TrainingMessage { get; set; } = "";

    private bool CanContinueTraining => !IsChangingPass &&
                                        Workspace is { IsTraining: false, IsEvaluating: false, CanTrain: true } &&
                                        (!HasSnapshot || IsAtEnd);

    [RelayCommand(CanExecute = nameof(CanContinueTraining))]
    private async Task ContinueTraining()
    {
        if (!CanContinueTraining)
            return;

        Pause();
        TrainingMessage = "";

        try
        {
            if (HasSnapshot)
            {
                IsChangingPass = true;
                await Task.Delay(PlaybackTiming.PassTransition);

                if (!Workspace.IsPlaybackActive)
                    return;
            }

            Workspace.TrainNextStep();
            IsChangingPass = false;
            TogglePlayback();
        }
        catch (InvalidOperationException exception)
        {
            Debug.WriteLine(exception);
            TrainingMessage = "Não foi possível continuar. Confira a taxa de aprendizagem e os exemplos usados no treinamento.";
        }
        finally
        {
            IsChangingPass = false;
        }
    }

    public string PlayLabel => IsPlaying ? "Pausar" : "Reproduzir";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(PlayLabel), nameof(PlayIcon))]
    public partial bool IsPlaying { get; set; }

    public event EventHandler? StateChanged;
    public event EventHandler? FocusRequested;

    public TrainingPlaybackViewModel(NetworkWorkspace workspace, OperationCatalog? operations = null)
    {
        Workspace = workspace;
        _operations = operations ?? new OperationCatalog();
        Workspace.PropertyChanged += OnWorkspaceChanged;

        _positionTimer.Tick += (_, _) =>
        {
            _positionTimer.Stop();

            IsRepositioning = false;

            Refresh();
        };

        _revealTimer.Tick += (_, _) => RevealCell();

        _timer.Tick += (_, _) =>
        {
            if (_revealTimer.IsEnabled)
                return;

            if (CanAdvanceCell)
                AdvanceCell();
            else if (CanNextOperation)
            {
                _cursor.MoveOperation(1);
                RefreshPosition();
            }
            else
                Pause();
        };

        LoadSnapshot();
    }

    private void OnWorkspaceChanged(object? sender, PropertyChangedEventArgs args)
    {
        if (args.PropertyName == nameof(NetworkWorkspace.LastStep))
            LoadSnapshot();

        if (args.PropertyName is nameof(NetworkWorkspace.HasExamples) or nameof(NetworkWorkspace.HasTrainableParameters))
            OnPropertyChanged(nameof(EmptyMessage));

        ContinueTrainingCommand.NotifyCanExecuteChanged();
    }

    private void LoadSnapshot()
    {
        Pause();

        _positionTimer.Stop();
        IsRepositioning = false;
        _updateLayout = false;

        var snapshot = Workspace.LastStep?.Snapshot;
        var graph = snapshot is null
            ? new PlaybackGraph([], [], [])
            : PlaybackGraphBuilder.FromTraining(snapshot, _operations);

        _graph = graph;
        _cursor = new PlaybackCursor(graph.Steps);
        Tensors = graph.Tensors;
        Steps = graph.Steps;

        Operations = [.. Steps.SelectMany(step => step.Calculations)];

        var selectedParameter = SelectedGoal?.Parameter.Snapshot.SourceNodeId;
        Goals = graph.Goals;

        // Update the selector's items before selecting an object from the new snapshot.
        OnPropertyChanged(nameof(Goals));
        SelectedGoal = Goals.FirstOrDefault(goal =>
            selectedParameter is not null &&
            goal.Parameter.Snapshot.SourceNodeId == selectedParameter) ?? Goals.FirstOrDefault();

        CanvasWidth = Tensors.Select(tensor => tensor.X + tensor.Width).DefaultIfEmpty(0).Max() + 40;
        CanvasHeight = Tensors.Select(tensor => tensor.Y + tensor.Height).DefaultIfEmpty(0).Max() + 40;

        Summary = snapshot is null
            ? ""
            : $"Passo {Workspace.LastStep!.Number} · {_operations.Optimizer(snapshot.OptimizerName).DisplayName} · " +
              $"taxa {snapshot.LearningRate:G4}.";

        foreach (var property in new[]
                 {
                     nameof(Tensors), nameof(Steps), nameof(Operations), nameof(CanvasWidth), nameof(CanvasHeight),
                     nameof(Summary), nameof(HasSnapshot), nameof(IsEmpty), nameof(EmptyMessage),
                     nameof(ContinueLabel), nameof(IsOverlayHidden)
                 })
            OnPropertyChanged(property);

        Refresh();

        FocusRequested?.Invoke(this, EventArgs.Empty);
    }

    private bool CanAdvanceCell => _cursor.CanAdvanceCell;
    private bool CanPlay => Steps.Count > 0;
    private bool CanNextOperation => _cursor.CanMoveOperation(1) || CanAdvanceCell;
    private bool CanPreviousOperation => _cursor.CanMoveOperation(-1);
    private bool CanNextContext => _cursor.CanMoveContext(1);
    private bool CanPreviousContext => _cursor.CanMoveContext(-1);

    [RelayCommand(CanExecute = nameof(CanNextOperation))]
    private void NextOperation()
    {
        if (_cursor.CanMoveOperation(1))
        {
            Navigate(() => _cursor.MoveOperation(1));

            return;
        }

        Pause();
        _cursor.CompleteOperation();
        Refresh();
    }

    [RelayCommand(CanExecute = nameof(CanPreviousOperation))]
    private void PreviousOperation() => Navigate(() => _cursor.MoveOperation(-1));

    [RelayCommand(CanExecute = nameof(CanNextContext))]
    private void NextContext() => Navigate(() => _cursor.MoveContext(1));

    [RelayCommand(CanExecute = nameof(CanPreviousContext))]
    private void PreviousContext() => Navigate(() => _cursor.MoveContext(-1));

    private void Navigate(Action move)
    {
        Pause();
        move();
        RefreshPosition();
    }

    private void RefreshPosition()
    {
        Refresh();
        FocusRequested?.Invoke(this, EventArgs.Empty);
        StartReveal(enteringOperation: true);
    }

    [RelayCommand]
    private void Restart()
    {
        Navigate(_cursor.Reset);
    }

    private void AdvanceCell()
    {
        _cursor.SelectNextCell();
        Refresh();
        StartReveal();
    }

    private void StartReveal(bool enteringOperation = false)
    {
        _revealTimer.Stop();

        if (!_cursor.ReadyToReveal)
            return;

        // Leave time to read the operands after selection; entering an operation also waits for the camera.
        _revealTimer.Interval = PlaybackTiming.CellTransition + PlaybackTiming.Observation +
                                (enteringOperation ? PlaybackTiming.Camera : TimeSpan.Zero);
        _revealTimer.Start();
    }

    private void RevealCell()
    {
        _revealTimer.Stop();

        if (!CanAdvanceCell)
            return;

        _cursor.RevealCell();
        Refresh();

        if (IsPlaying)
        {
            _timer.Stop();
            _timer.Start();
        }
    }

    [RelayCommand(CanExecute = nameof(CanPlay))]
    private void TogglePlayback()
    {
        if (IsPlaying)
        {
            Pause();

            return;
        }

        if (!_revealTimer.IsEnabled)
            StartReveal();

        IsPlaying = true;

        _timer.Start();
    }

    public void Pause()
    {
        _timer.Stop();
        _revealTimer.Stop();

        IsPlaying = false;

    }

    private void Refresh()
    {
        var frame = Calculation.Present(
            ActiveStep,
            ActiveOperation,
            _cursor.OperationIndex,
            ActiveCell,
            !AnimatesCells || _cursor.CompletedCells > _cursor.SelectedCell
        );

        var focus = frame.Focus.ToList();

        if (AnimatesCells)
            focus.Add(new CellFocus(ActiveOperation!.Output.Id,
                ActiveCell));

        var updating = ActiveStep?.Phase == PlaybackPhase.Update;

        if (updating != _updateLayout)
        {
            _updateLayout = updating;
            IsRepositioning = true;
            _positionTimer.Stop();
            _positionTimer.Start();
        }

        ParameterUpdateLayout.Present(_graph, updating);
        PlaybackScene.Present(
            _graph,
            _cursor,
            focus,
            updating,
            showUpdateCalculations: !IsRepositioning
        );

        foreach (var goal in Goals)
            goal.Focus(ActiveStep?.ForwardOutput);

        foreach (var property in new[]
                 {
                     nameof(ActiveOperation), nameof(ActiveStep), nameof(ActiveCell), nameof(AnimatesCells),
                     nameof(PhaseLabel), nameof(ShowGoalOverlay), nameof(IsAtEnd), nameof(NextOperationIcon),
                     nameof(PreviousOperationIcon)
                 })
            OnPropertyChanged(property);

        NextOperationCommand.NotifyCanExecuteChanged();
        PreviousOperationCommand.NotifyCanExecuteChanged();
        NextContextCommand.NotifyCanExecuteChanged();
        PreviousContextCommand.NotifyCanExecuteChanged();
        ContinueTrainingCommand.NotifyCanExecuteChanged();
        TogglePlaybackCommand.NotifyCanExecuteChanged();

        StateChanged?.Invoke(this,
            EventArgs.Empty);
    }

    public Rect GetFocusBounds()
    {
        if (Tensors.Count == 0)
            return new Rect(0, 0, 1, 1);

        var tensors = ActiveOperation is { } active
            ? active.Inputs.Append(active.Output).Distinct()
            : _graph.InitialValues.Count > 0 ? _graph.InitialValues : [Tensors[0]];

        var bounds = tensors.Select(tensor => new Rect(tensor.X, tensor.Y, tensor.Width, tensor.Height));

        return bounds
            .Aggregate((left, right) => left.Union(right))
            .Inflate(24);
    }
}
