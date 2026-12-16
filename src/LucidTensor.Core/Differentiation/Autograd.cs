namespace LucidTensor.Core;

/// <summary>Controls graph recording for the current asynchronous execution flow.</summary>
public static class Autograd
{
    private static readonly AsyncLocal<int> DisabledDepth = new();

    /// <summary>Whether operations involving gradient-tracking inputs can record a differentiation graph.</summary>
    public static bool IsRecording => DisabledDepth.Value == 0;

    /// <summary>Disables graph recording until the returned scope is disposed.</summary>
    /// <remarks>Scopes may be nested. Recording resumes after all active scopes in this execution flow are disposed.</remarks>
    public static IDisposable NoGrad()
    {
        DisabledDepth.Value++;
        return new Scope();
    }

    private sealed class Scope : IDisposable
    {
        private bool _disposed;

        public void Dispose()
        {
            if (_disposed)
                return;

            DisabledDepth.Value--;
            _disposed = true;
        }
    }
}
