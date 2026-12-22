# Runs the breaking demo as a game window, without the editor around it.
#
#   .\play_slice_demo.ps1 -Project C:\path\to\MyProject\MyProject.uproject
#   .\play_slice_demo.ps1 -Project ... -Width 1280 -Height 720
#   .\play_slice_demo.ps1 -Project ... -Fullscreen
#
# The project needs the SliceSim plugin built in and the level made by setup_slice_sim.py.  The editor's own
# windows cost about half of each frame's game-thread time in Play, so this is the faster way to show the demo.
# Alt+F4 closes it.  -Engine names the engine's folder where it is not found from the project file.
param(
    [Parameter(Mandatory = $true)][string]$Project,
    [string]$Engine = "",
    [string]$Level = "/Game/SliceSim/L_SliceDemo",
    [int]$Width = 1600,
    [int]$Height = 900,
    [switch]$Fullscreen
)

$Project = (Resolve-Path $Project).Path
if (-not $Engine) {
    # An engine installed by the Epic launcher is named in the project file.  Look for it in the registry, then
    # in the folders the launcher installs to.
    $version = (Get-Content $Project -Raw | ConvertFrom-Json).EngineAssociation
    foreach ($hive in "HKCU:", "HKLM:") {
        $key = "$hive\SOFTWARE\EpicGames\Unreal Engine\$version"
        if (-not $Engine -and $version -and (Test-Path $key)) { $Engine = (Get-ItemProperty $key).InstalledDirectory }
    }
    foreach ($folder in "$env:USERPROFILE\Epic Games\UE_$version", "$env:ProgramFiles\Epic Games\UE_$version") {
        if (-not $Engine -and $version -and (Test-Path "$folder\Engine\Binaries\Win64\UnrealEditor.exe")) { $Engine = $folder }
    }
}
$editor = if ($Engine) { Join-Path $Engine "Engine\Binaries\Win64\UnrealEditor.exe" } else { "" }
if (-not $editor -or -not (Test-Path $editor)) {
    Write-Error "The engine was not found. Pass -Engine with its folder, the one that holds Engine\Binaries."
    exit 1
}

$window = if ($Fullscreen) { @("-fullscreen") } else { @("-windowed", "-ResX=$Width", "-ResY=$Height") }
Start-Process -FilePath $editor -ArgumentList (@("`"$Project`"", $Level, "-game", "-log") + $window)
