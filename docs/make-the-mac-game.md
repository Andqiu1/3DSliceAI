# Make the village game for the Mac

For whoever has the Mac. One script does all the work: it makes the Unreal project, builds it and packs the game. You install four things, run one command and try the game at the end.

Unreal can only make a Mac game on a Mac, so we can't do this on the Windows laptop. It has been run to the end on one Mac (macOS 27, Xcode 27.3, Apple silicon). On another one something may need fixing, see "If a step fails" below. The game runs on Macs with Apple silicon only.

## 1. Install

| What | How to check it |
|---|---|
| macOS 14 or newer | Apple menu > About This Mac |
| Unreal Engine 5.9, from the Epic Games Launcher | it is listed under Library in the launcher |
| Xcode 15.2 or newer, from the App Store. Epic builds with 26.1.1 | `xcodebuild -version` |
| Python 3.10 or newer, from python.org or Homebrew. The one that comes with Xcode is too old | `python3 --version` |

Open Xcode once and let it finish installing. Then, in a terminal:

```
sudo xcode-select -s /Applications/Xcode.app
```

With Xcode 26 or newer, also get Apple's shader compiler, which is no longer part of Xcode itself:

```
xcodebuild -downloadComponent MetalToolchain
```

## 2. Run it

Go to your copy of the repository, then:

```
git pull
python3 -m venv ~/village-python
source ~/village-python/bin/activate
pip install torch numpy pillow onnx
python unreal/make_village_game.py
```

The bank, the golems, building, the wrecking day and the office park (December 23) have only been compiled on Windows so far. The Mac's compiler is stricter, so the `build` or `package` step may stop at a line it does not accept: send us those lines, see the end of this page.

Keep the Mac plugged in and awake. The first run takes long, because Unreal prepares every shader. We don't know how long on a Mac. Later runs only do what has changed.

It works in `~/VillageBuild`, outside the repository, and goes through six steps:

| Step | What it does | Its log in `~/VillageBuild` |
|---|---|---|
| `project` | makes a small Unreal project with the village's code in it | none |
| `data` | writes the networks, the photographed stones and the hands | `networks.log`, `photos.log` |
| `build` | compiles the code for the Unreal editor | `build.log` |
| `setup` | makes the materials and the level, without a window, so nothing seems to happen for a while | `setup.log`, `setup_golems.log` |
| `package` | compiles the game and packs it | `package.log` |
| `finish` | checks that everything is there and adds `How to play.txt` | none |

The game is then `~/VillageBuild/Game/Mac/AbandonedVillage.app`.

If you open a new terminal later, run the `source` line again before the script.

## 3. Try the game

Open it and check these. Tell us which ones fail.

- [ ] The loading screen comes up, and the village appears after a minute or two. Each village makes its textures only the first time.
- [ ] Walls, roofs and the ground have their textures. Nothing is plain grey or black.
- [ ] W A S D, Space and the mouse work, and the cursor never leaves the game while you click.
- [ ] The hammer (1), pickaxe (2) and axe (3) break walls, and the axe fells a tree.
- [ ] The hands (4) pick up a brick and throw it.
- [ ] The game asks at the start which way to play, and the menu (E) can switch between the free village and a wrecking day.
- [ ] Free village: F picks up broken pieces for the bank, B opens the bank, and 100 kg of one stuff make a golem that walks, follows you and has its paint and shining eyes.
- [ ] Free village: Build (5) puts a part from the bank in place, and a tool breaks it again.
- [ ] Wrecking day: the clock, the points and the job cards show, breaking raises the level, and from level 3 Q throws a powder crate that takes a wall down. The picture should stay fluid enough while the pieces fly; tell us if it stops for seconds.
- [ ] After a wrecking day, the free village still has its bank and its golems.
- [ ] E opens the menu, and Cmd+Q closes the game.

For a demo on this Mac, open the villages and office parks you want to show once beforehand, so their textures are ready.

## 4. Send it

Pack it with this command. It keeps the app's signature whole, which some other ways of zipping do not:

```
ditto -c -k --sequesterRsrc --keepParent ~/VillageBuild/Game/Mac ~/Desktop/AbandonedVillage-Mac.zip
```

- Do not add the zip to git, it is too big for the repository. It goes on the release page, see below.
- Leave `How to play.txt` in it. It credits Artec 3D for the scan of the hands, which their licence asks for.
- Another Mac refuses to open the game at first, because no developer Apple knows has signed it. Try to open it once, then allow it under System Settings > Privacy & Security > Open Anyway.

## 5. Release both games on one page

A GitHub release is a page of the repository with files to download. Both of us can edit it.

1. The Windows side makes a draft with the version's tag (`village-v4` is the game with the office park, the screens put in order and the fixes of December 30), attaches `AbandonedVillage-Windows.zip` and saves it as a draft. Only people who can push to the repository see a draft.
2. The Mac side opens the [releases page](https://github.com/Andqiu1/3DSliceAI/releases), clicks the pencil on the draft, drops `AbandonedVillage-Mac.zip` into the box for files and waits until the upload ends. A file may have up to 2 GB.
3. Whoever comes last checks that both zips are listed and clicks **Publish release**.

To replace a game later, edit the release, remove the old zip and attach the new one.

## If a step fails

The script stops, prints the lines that look like errors and names the log. Then:

1. Send us the name of the step, those lines and the log file.
2. After a fix, go on from the step that failed instead of starting over. For example, if `setup` failed:

   ```
   python unreal/make_village_game.py setup package finish
   ```

Things we would look at first:

| What you see | Try |
|---|---|
| "Unreal Engine 5.9 was not found" | name the folder that has `Engine` in it: `--engine "/Users/Shared/Epic Games/UE_5.9"` |
| `build` complains about Xcode or an SDK | the `xcode-select` line above. Unreal 5.9 accepts Xcode 15.2 to 27.9 |
| `setup` or `package` complains about Metal or `metal` | the `MetalToolchain` line above |
| `build` or `package` stops at a file named `Village...` | a real mistake in our code that only shows on a Mac. Send us the lines |
| `package` complains about signing | send us the lines. The settings are under `XcodeProjectSettings` in `unreal/make_village_game.py` |

If you fix something yourself, change it in the repository (`unreal/Village` or `unreal/make_village_game.py`) and not in `~/VillageBuild`, because the script writes over its copy. Then commit and push it, so the Windows game gets it too.

More about the game is in [its README](../unreal/Village/README.md).
