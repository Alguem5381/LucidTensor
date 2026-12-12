namespace LucidTensor.UI.Playback.State;

// The observation delay starts after selection; a new operation also waits for camera travel.
public static class PlaybackTiming
{
    public static TimeSpan CellTransition { get; } = TimeSpan.FromMilliseconds(120);
    public static TimeSpan Observation { get; } = TimeSpan.FromMilliseconds(800);
    public static TimeSpan Camera { get; } = TimeSpan.FromMilliseconds(800);
    public static TimeSpan PassTransition { get; } = TimeSpan.FromMilliseconds(300);
}
