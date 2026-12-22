# Packages the demos as a standalone Windows game: a folder with an .exe that runs without Unreal.  It holds the levels
# the project has: the block to break (setup_slice_sim.py) and the abandoned village (setup_village.py).
#
#   .\package_slice_demo.ps1 -Project C:\path\to\MyProject\MyProject.uproject -Out C:\path\to\MyProjectGame
#
# It builds the game, cooks the levels and writes the game to <Out>\Windows.  Then it adds what the packager
# does not pick up by itself:
#   - the data the plugins read from outside Content at run time, <Project>\SliceData and <Project>\VillageData
#   - "Play breaking demo.bat" and "Play village.bat", which start each level (the project's default map may be another)
# The ground's tile material is loaded by name at run time, so its folder is cooked by name too.
# The first run compiles every shader and can take most of an hour on a laptop; later runs take minutes.
# Close a game that is still open from <Out> first: its files cannot be written over while it runs.
# -Engine names the engine's folder where it is not found from the project file.
param(
    [Parameter(Mandatory = $true)][string]$Project,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Engine = "",
    [string[]]$Level = @("/Game/SliceSim/L_SliceDemo", "/Game/Village/VillageMap"),
    [string]$Configuration = "Development"
)

$Project = (Resolve-Path $Project).Path
$folder = Split-Path $Project
$name = [IO.Path]::GetFileNameWithoutExtension($Project)
if (-not $Engine) {
    # An engine installed by the Epic launcher is named in the project file.  Look for it in the registry, then
    # in the folders the launcher installs to.
    $version = (Get-Content $Project -Raw | ConvertFrom-Json).EngineAssociation
    foreach ($hive in "HKCU:", "HKLM:") {
        $key = "$hive\SOFTWARE\EpicGames\Unreal Engine\$version"
        if (-not $Engine -and $version -and (Test-Path $key)) { $Engine = (Get-ItemProperty $key).InstalledDirectory }
    }
    foreach ($place in "$env:USERPROFILE\Epic Games\UE_$version", "$env:ProgramFiles\Epic Games\UE_$version") {
        if (-not $Engine -and $version -and (Test-Path "$place\Engine\Build\BatchFiles\RunUAT.bat")) { $Engine = $place }
    }
}
$uat = if ($Engine) { Join-Path $Engine "Engine\Build\BatchFiles\RunUAT.bat" } else { "" }
if (-not $uat -or -not (Test-Path $uat)) {
    Write-Error "The engine was not found. Pass -Engine with its folder, the one that holds Engine\Build."
    exit 1
}

$Level = @($Level | Where-Object { Test-Path "$folder\Content\$($_ -replace '^/Game/', '' -replace '/', '\').umap" })
if (-not $Level) { Write-Error "The project has none of the levels. Run setup_slice_sim.py or setup_village.py in it first."; exit 1 }

$game = Join-Path $Out "Windows"
$open = Get-Process -Name $name -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -and $_.Path.StartsWith($game, [StringComparison]::OrdinalIgnoreCase) }
if ($open) {
    Write-Error "The game in $game is open. Close it and run this again."
    exit 1
}
# The staged copy of the last run is cleared here and not left to the packager.  With such a copy in place the
# packager twice stopped while clearing it, with no error and exit code 0, and the old game stayed where it was.
$staged = "$folder\Saved\StagedBuilds\Windows"
if (Test-Path $staged) { Remove-Item $staged -Recurse -Force }
$began = Get-Date

$arguments = @("BuildCookRun", "-project=`"$Project`"", "-noP4", "-platform=Win64", "-clientconfig=$Configuration",
    "-build", "-cook", "-iterativecooking", "-map=$($Level -join '+')", "-stage", "-pak", "-archive", "-archivedirectory=`"$Out`"",
    "-nocompileeditor", "-skipbuildeditor", "-nodebuginfo", "-utf8output", "-unattended")
if (Test-Path "$folder\Source\$name.Target.cs") { $arguments += "-target=$name" }
if (Test-Path "$folder\Content\InfiniteTexture") { $arguments += "-cookdir=`"$folder\Content\InfiniteTexture`"" }
& $uat @arguments
if ($LASTEXITCODE -ne 0) {
    Write-Error "Packaging failed (exit code $LASTEXITCODE). The lines above say where."
    exit $LASTEXITCODE
}

# Exit code 0 is not enough (see above): the game's files have to be there, and written by this run.
$written = Get-ChildItem "$game\$name\Content\Paks\*.pak" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
if (-not (Test-Path "$game\$name.exe") -or -not $written -or $written.LastWriteTime -lt $began) {
    Write-Error "The packager ended without an error, but it did not write a new game to $game. Its last lines above say how far it got."
    exit 1
}
foreach ($data in "SliceData", "VillageData") {
    if (-not (Test-Path "$folder\$data")) { continue }
    robocopy "$folder\$data" "$game\$name\$data" /E /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Write-Error "Copying $data into the game failed."; exit 1 }
}
# The block's networks share a pool of threads, if the project says so.  The village makes its textures on eight threads of
# its own at once, so there each network gets one thread; with a pool they would all fight for it.
$single = "-ini:Engine:[/Script/NNERuntimeORT.NNERuntimeORTSettings]:GameThreadingOptions=(bUseGlobalThreadPool=False,IntraOpNumThreads=1,InterOpNumThreads=1,ExecutionMode=SEQUENTIAL)"
$starts = @{ "/Game/SliceSim/L_SliceDemo" = "Play breaking demo"; "/Game/Village/VillageMap" = "Play village" }
foreach ($one in $Level) {
    $needs = if ($one -like "*Village*") { "VillageData" } else { "SliceData" }
    if (-not (Test-Path "$folder\$needs")) { Write-Warning "No $needs folder in the project: $one will start without its networks." }
    $title = if ($starts[$one]) { $starts[$one] } else { "Play " + ($one -split "/")[-1] }
    $more = if ($one -like "*Village*") { " $single" } else { "" }
    $start = "@echo off`r`nrem Alt+F4 closes the game.`r`nstart `"`" `"%~dp0$name.exe`" $one -windowed -ResX=1280 -ResY=720$more %*`r`n"
    [IO.File]::WriteAllText("$game\$title.bat", $start, [Text.Encoding]::ASCII)
}
"The game is in $game. Start it with one of the 'Play ...' files there."
exit 0
