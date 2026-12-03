# Defect: the dx = 0.5 mm grid aborts with a heap-corruption crash (m29774)

## What was observed

The case's finest grid (`dx = 0.5 mm`) cannot be re-run with the **current**
code: the 61-frame ensemble job aborts inside glibc's allocator.

| job | node | command | rc | message |
|---|---|---|---|---|
| `cj7140` | n315 | `ensemble_peak.py --dx 0.0005 --frames 61 --threads 8` | 134 | `free(): corrupted unsorted chunks` / `Aborted (core dumped)` |
| `cj7152` | n330 | `ensemble_peak.py --dx 0.0005 --frames 7 --threads 8` | 134 | `free(): corrupted unsorted chunks` / `Aborted (core dumped)` |

Both jobs were run from this worktree (`stage_dir=/root/tp-agent/work/m29774`,
branch `agent/m29774`) on **two different cluster nodes**, and the diagnostic job
used only **7 frames instead of 61**.

## What it rules out

* **node specific** -- two different nodes, same abort;
* **scale / memory pressure** -- the 7-frame job crashes just as hard (the node
  had ~945 GB free; the abort is a heap *corruption*, not an OOM);
* **a change made in this round** -- the solver (`src/tensorsph/wedge_entry.py`)
  and the estimator (`benchmarks/case_sph_wedge_entry_2d/ensemble_peak.py`) were
  not touched by m29774; the commit range of this round adds only new scripts,
  tests, documents and artefacts.

## What it implies

* The committed `ensemble_dx0.5mm_c0v20.json` (m17899-era code) is **not
  reproducible with the current code** -- not "stale", *unobtainable*.  The
  dx = 0.5 mm row of the ladder therefore keeps the older artefact and is
  explicitly marked as such in the report and in the run manifest.
* The grid was already non-judgeable in the older reading
  (`U_g = 20.9 % > 15 %`), so the case verdict (one judgeable grid at
  dx = 1 mm) is unchanged; but the *convergence* question of the case cannot be
  closed while the finest grid crashes.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=8 python3 \
  benchmarks/case_sph_wedge_entry_2d/ensemble_peak.py \
  --dx 0.0005 --frames 7 --threads 8 --out /tmp/dx05_diag
# -> free(): corrupted unsorted chunks ; Aborted (core dumped) ; rc=134
```

(the same command with `--dx 0.002` and `--dx 0.001` runs to completion and
reproduces the committed numbers bit-exactly, so the fault is specific to the
0.5 mm grid, not to the code path in general).

## Where to look first

* the resolution-band estimator at the finest grid uses the largest bin counts
  (`BAND_GRID` reaches ~120 bins at dx = 0.5 mm, see the note in
  `ensemble_peak.py`), so any array sized from a *coarse* bin assumption in the
  band path is a prime suspect for a buffer overrun;
* the wall-particle extrapolation and the neighbour search scale with the
  particle count at this grid.

This note is a defect report, not a fix: m29774 did not change the solver.
