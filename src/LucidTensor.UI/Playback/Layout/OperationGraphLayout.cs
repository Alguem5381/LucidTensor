using LucidTensor.UI.ViewModels;

namespace LucidTensor.UI.Playback.Layout;

// Tensor identity is preserved; branches share operands and only occupy separate rows where they diverge.
internal sealed class OperationGraphLayout
{
    private const double NodeGap = 24;
    private const double LayerGap = 48;
    private readonly IReadOnlyList<OperationViewModel> _operations;
    private readonly bool _vertical;
    private readonly Dictionary<TensorViewModel, int> _ranks = [];
    private readonly Dictionary<int, TensorViewModel[]> _layers;
    private readonly Dictionary<int, double> _sizes = [];
    private readonly Dictionary<int, double> _offsets = [];

    public double Width { get; private set; }
    public double Height { get; private set; }
    public IReadOnlyDictionary<TensorViewModel, int> Ranks => _ranks;

    public OperationGraphLayout(IReadOnlyList<OperationViewModel> operations, bool vertical)
    {
        _operations = operations;
        _vertical = vertical;

        foreach (var operation in operations)
        {
            foreach (var input in operation.Inputs)
                _ranks.TryAdd(input, 0);

            _ranks[operation.Output] = operation.Inputs.Max(input => _ranks[input]) + 2;
        }

        if (vertical)
        {
            var produced = operations.Select(operation => operation.Output).ToHashSet();

            foreach (var tensor in _ranks.Keys.Where(tensor => !produced.Contains(tensor)).ToArray())
                _ranks[tensor] = operations.Where(operation => operation.Inputs.Contains(tensor))
                    .Min(operation => _ranks[operation.Output] - 2);
        }

        _layers = _ranks.GroupBy(pair => pair.Value).ToDictionary(group => group.Key,
            group => group.Select(pair => pair.Key).OrderBy(tensor => tensor.Snapshot.Creator is null ? 0 : 1).ToArray());
    }

    public void Measure()
    {
        _sizes.Clear();
        _offsets.Clear();
        Width = Height = 0;
        var end = _ranks.Values.DefaultIfEmpty(0).Max();
        var offset = 0.0;

        for (var rank = 0; rank <= end; rank++)
        {
            double size;

            if (_layers.TryGetValue(rank, out var tensors))
            {
                size = tensors.Max(tensor => _vertical ? tensor.Height : tensor.Width);
                var breadth = tensors.Sum(tensor => _vertical ? tensor.Width : tensor.Height) + (tensors.Length - 1) * NodeGap;

                if (_vertical)
                    Width = Math.Max(Width, breadth);
                else
                    Height = Math.Max(Height, breadth);
            }
            else
                size = _operations.Where(operation => _ranks[operation.Output] - 1 == rank)
                    .Select(operation => _vertical ? operation.Height : operation.Width).DefaultIfEmpty(0).Max();

            _sizes[rank] = size;
            _offsets[rank] = offset;
            offset += size + LayerGap;
        }

        if (_vertical)
            Height = offset - LayerGap;
        else
            Width = offset - LayerGap;
    }

    public double LayerCenter(int rank) => _offsets[rank] + _sizes[rank] / 2;

    public void Arrange(double left, double top)
    {
        foreach (var (rank, tensors) in _layers)
        {
            var breadth = tensors.Sum(tensor => _vertical ? tensor.Width : tensor.Height) + (tensors.Length - 1) * NodeGap;
            var cross = _vertical ? left + Width - breadth : top + (Height - breadth) / 2;

            foreach (var tensor in tensors)
            {
                tensor.X = _vertical ? cross : left + _offsets[rank] + (_sizes[rank] - tensor.Width) / 2;
                tensor.Y = _vertical ? top + _offsets[rank] + (_sizes[rank] - tensor.Height) / 2 : cross;
                cross += (_vertical ? tensor.Width : tensor.Height) + NodeGap;
            }
        }

        foreach (var operation in _operations)
        {
            var rank = _ranks[operation.Output] - 1;
            operation.IsVertical = _vertical;
            operation.X = _vertical
                ? operation.Output.X + (operation.Output.Width - operation.Width) / 2
                : left + _offsets[rank] + (_sizes[rank] - operation.Width) / 2;
            operation.Y = _vertical
                ? top + _offsets[rank] + (_sizes[rank] - operation.Height) / 2
                : operation.Output.Y + (operation.Output.Height - operation.Height) / 2;
        }
    }
}
