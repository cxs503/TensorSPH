"""CASE-SPH-WEDGE-ENTRY-2D settlement: reproduce the p_max table (m28205).

Runs the TensorSPH ``WedgeImpact`` solver for the 2D wedge water-entry
slamming-pressure case at the predeclared angles beta in {10, 20, 30} deg
(constant velocity V = 1 m/s, particle spacing dx = 4 mm) through the
*established* measurement operator of ``benchmarks/case_sph_wedge_entry_2d/
ensemble_peak.py`` (61 self-similar frames, sample-gated resolution-band
binning, ``resolution_band.peak_median`` -- the same robust statistic the
committed ladder/ensemble artefacts report), and compares every reading with
the two analytic anchors:

* Wagner (1932) -- the closed-form asymptotic solution of the same
  idealisation (``Cp_max = C^2 + 1``, ``Cp_centre = 2 C``, ``C = pi/(2 tan b)``);
* Zhao & Faltinsen (1993) composite value (``Cp_max`` in q units at each
  tabulated angle), tracked through the open-access Table 1 of Jain et al.
  (2022) JFM 934 A26 (``refs.json``).

The script is deterministic (no RNG in the solver; the bootstrap in
``ensemble_peak.analyse`` is seeded) and writes:

* ``docs/m28205/pmax_table.json``  -- machine-readable table (all numbers);
* ``docs/m28205/pmax_table.csv``   -- the same table for eyeballing;
* ``docs/m28205/pmax_table.md``    -- the markdown table used by the report.

Usage::

    python docs/m28205/reproduce_pmax_table.py

Per-case wall time at dx = 4 mm is ~40-90 s (61 frames + resolution-band
analysis), so the 3-angle sweep is a ~5 min local run (inside the <10 min
short-test budget).  The finer rungs (dx = 2/1/0.5 mm) are already committed
as ``docs/artifacts/case_sph_wedge_entry_2d_*`` and are *not* re-run here; the
script reads them for the convergence column of the table.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks" / "case_sph_wedge_entry_2d"))

import torch  # noqa: E402

from ensemble_peak import collect, analyse  # noqa: E402
from literature_refs import cp_max_model  # noqa: E402
from tensorsph.wedge_entry import (  # noqa: E402
    wagner_c_coeff,
    wagner_peak_over_q,
    wagner_p_over_q,
    rel_err_safe,
)

# --------------------------------------------------------------------------- #
# Predeclared design (frozen before any run)
# --------------------------------------------------------------------------- #
ANGLES_DEG = (10.0, 20.0, 30.0)
VELOCITY = 1.0
DX = 4.0e-3          # coarsest rung: ~3000 fluid particles
FRAMES = 61          # the self-similar ensemble size of the committed artefacts
C0_FACTOR = 20.0
THREADS = 4


def wagner_ref(beta_deg: float) -> dict:
    beta = math.radians(beta_deg)
    C = wagner_c_coeff(beta)
    return {"C": C, "cp_max": wagner_peak_over_q(beta),
            "cp_centre": float(wagner_p_over_q(0.0, beta))}


def main() -> None:
    out = {"case": "CASE-SPH-WEDGE-ENTRY-2D", "mission": "m28205",
           "design": {"angles_deg": list(ANGLES_DEG), "velocity": VELOCITY,
                      "dx": DX, "frames": FRAMES, "c0_factor": C0_FACTOR},
           "rows": []}

    for beta_deg in ANGLES_DEG:
        w = wagner_ref(beta_deg)
        zf = cp_max_model("COM", beta_deg)
        t0 = time.time()
        case = collect(DX, VELOCITY, FRAMES, C0_FACTOR, THREADS,
                       beta_deg=beta_deg)
        result = analyse(case)
        wall = time.time() - t0
        rb = result["by_frames"]["61"]["resolution_band"]
        peak = rb["peak_median"]
        spread = rb["spread_rel"]
        row = {
            "beta_deg": beta_deg, "dx": DX, "velocity": VELOCITY,
            "cp_band_peak_median": peak,
            "cp_band_spread_rel": spread,
            "cp_centre_mean": None,   # filled below from the frame scan
            "cp_footprint_max": None,
            "n_fluid": case["cfg"].get("n_fluid", None),
            "steps": case["steps"], "wall_seconds": round(wall, 1),
            "wagner_cp_max": w["cp_max"], "wagner_cp_centre": w["cp_centre"],
            "wagner_C": w["C"], "zf_com_cp_max": zf,
            "err_band_peak_vs_zf": rel_err_safe(peak, zf),
            "err_band_peak_vs_wagner": rel_err_safe(peak, w["cp_max"]),
            "judgeable": bool(spread == spread and spread < 0.15),
        }
        # centre / footprint from the frame scan (last frame)
        scan = result["frame_scan"]
        if scan:
            row["cp_centre_mean"] = scan[-1]["cp_centre"]
            row["cp_footprint_max"] = scan[-1]["cp_footprint_max"]
        out["rows"].append(row)
        print(f"beta={beta_deg:g} deg  dx={DX*1e3:g} mm  "
              f"peak_median={peak:.4f}  zf_com={zf:.4f}  "
              f"err_vs_zf={row['err_band_peak_vs_zf']*100:+.2f}%  "
              f"spread={spread*100:.1f}%  judgeable={row['judgeable']}  "
              f"({wall:.0f}s)")

    # --- convergence column from the committed finer rungs (beta = 30 deg)
    ens_dir = ROOT / "docs" / "artifacts" / "case_sph_wedge_entry_2d_ensemble"
    conv = []
    if ens_dir.is_dir():
        for p in sorted(ens_dir.glob("ensemble_*.json")):
            art = json.loads(p.read_text())
            if art.get("config", {}).get("beta_deg") != 30.0:
                continue
            dx = art["config"]["dx"]
            rb = art["by_frames"]["61"]["resolution_band"]
            conv.append({"dx": dx, "cp_band_peak_median": rb["peak_median"],
                         "spread_rel": rb["spread_rel"],
                         "err_vs_wagner_median": rb.get("err_vs_wagner_median")})
    conv.sort(key=lambda r: -r["dx"])
    out["convergence_beta30"] = conv

    # --- write artefacts
    (HERE / "pmax_table.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    cols = ("beta_deg", "dx", "velocity", "cp_band_peak_median",
            "cp_band_spread_rel", "cp_centre_mean", "cp_footprint_max",
            "steps", "wall_seconds", "wagner_cp_max", "wagner_cp_centre",
            "zf_com_cp_max", "err_band_peak_vs_zf", "err_band_peak_vs_wagner",
            "judgeable")
    with (HERE / "pmax_table.csv").open("w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in out["rows"]:
            fh.write(",".join(f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c])
                              for c in cols) + "\n")
    lines = ["| beta (deg) | dx (mm) | V (m/s) | Cp_peak_median | Z&F COM | "
             "err vs Z&F | spread | judgeable | Wagner Cp_max | err vs Wagner |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        lines.append(
            f"| {r['beta_deg']:g} | {r['dx']*1e3:g} | {r['velocity']:g} "
            f"| {r['cp_band_peak_median']:.4f} | {r['zf_com_cp_max']:.4f} "
            f"| {r['err_band_peak_vs_zf']*100:+.2f}% "
            f"| {r['cp_band_spread_rel']*100:.1f}% | {r['judgeable']} "
            f"| {r['wagner_cp_max']:.4f} | {r['err_band_peak_vs_wagner']*100:+.2f}% |")
    (HERE / "pmax_table.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {HERE}/pmax_table.{{json,csv,md}}")


if __name__ == "__main__":
    main()
