using Android.App;
using Android.Content.PM;
using Avalonia;
using Avalonia.Android;

namespace LucidTensor.UI.Android;

[Activity(
    Label = "LucidTensor",
    Theme = "@style/MyTheme.NoActionBar",
    Icon = "@drawable/lucidtensor_logo",
    MainLauncher = true,
    ConfigurationChanges = ConfigChanges.Orientation | ConfigChanges.ScreenSize | ConfigChanges.UiMode)]
public class MainActivity : AvaloniaMainActivity
{
}
