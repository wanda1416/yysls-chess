# Using an external engine

The endgame assistant can solve positions in two ways:

| Mode | What it is | When to use |
|---|---|---|
| Built-in solver | Rules, mate search and material fallback that ship with the plugin | Zero setup; positions with a clear forced mate |
| External engine | A UCI/UCCI engine you download yourself (e.g. Pikafish) | Actually winning technical endgames |

The plugin **never bundles or ships an engine**. Downloading, licensing and legality of
the engine are your responsibility; the plugin only speaks the protocol to the executable
already on your machine.

[中文说明](engine.md)

---

## 1. Which engine

**Pikafish** (open-source xiangqi engine, GPL-3.0) is recommended:

- Releases: <https://github.com/official-pikafish/Pikafish/releases>
- Each release ships one `.7z` containing:
  - `Pikafish-Windows-x86-64-universal.exe` (picks the instruction set at runtime)
  - `pikafish.nnue` (neural network weights, ~48 MB)

UCCI engines such as ElephantEye also work: the adapter tries the UCCI handshake first
and falls back to UCI.

## 2. Install

1. Download the latest `.7z` and extract it to a stable folder, e.g. `C:\Tools\pikafish\`
2. **Keep `pikafish.nnue` next to the executable**, otherwise the engine fails to start
3. No administrator rights or `PATH` changes are needed

## 3. Configure the plugin

1. Open the **Endgame assistant** tab on the right side of lvjiang
2. Click **External engine**, then **Browse…** and pick the `.exe`
3. Click **Auto play** if you want the plugin to move the pieces itself
4. **Think time** defaults to 1200 ms; 300 ms is usually enough for Pikafish
5. Click **Start**

The path and toggles are remembered for next time.

## 4. Where settings live

```
<lvjiang>/config/session/yysls_chess/settings.json
```

```json
{
  "engine_path": "C:\\Tools\\pikafish\\Pikafish-Windows-x86-64-universal.exe",
  "think_ms": 1200,
  "auto_mode": true,
  "engine_mode": true
}
```

This follows the host `plugin_data_dir` convention: back up this file together with the
engine folder and you can move to another machine.

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Engine failed to start" | Wrong path or deleted executable; browse again |
| "Engine did not respond (timeout)" | Missing `pikafish.nnue`, or blocked by antivirus |
| A 2–3 s pause after Start | Normal: loads the 48 MB NNUE weights once |
| "The move did not take effect" | The engine's move does not fit the read board (bad recognition); check the board |
| Weak moves | Make sure the stats line says "Solver: External engine"; the built-in solver only counts material |

## 6. Protocol used

```
→ ucci            (falls back to uci; Pikafish speaks the latter)
← ucciok / uciok
→ position fen <board>  <w|b> - - 0 1
→ go movetime <ms>
← info ... score cp N / score mate N
← bestmove <e4e5>
```

When the engine reports `score mate N`, the UI shows "Mate in N".
