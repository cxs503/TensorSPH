"""Benchmark-target integrity audit for the FSI2 anchor (machine-generated).

Writes, with no hand-typed numbers:

* ``artifacts/xval_fsi2/parameter_gate.json``  -- the full audit bundle
* ``docs/xval_fsi2/fig_parameter_gate.png``    -- group-wise error + time coverage
* ``docs/xval_fsi2/PARAMETER_TABLE_INTEGRITY.md`` -- the audit document

Run: ``PYTHONPATH=src python benchmarks/xval_fsi2/parameter_gate.py``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorsph import fsi2_parameter_gate as gate  # noqa: E402
from tensorsph.fsi2_similarity import BENCHMARK_FSI2, similarity_report  # noqa: E402

ART = ROOT / "artifacts" / "xval_fsi2"
DOCS = ROOT / "docs" / "xval_fsi2"

#: Candidate production resolutions: (label, dx [m], c0 [m/s], sound speed
#: relation actually used by the shipped case is c0 = 30 m/s at dx = 0.02).
RESOLUTIONS = (("dx=0.020 m", 0.020), ("dx=0.010 m", 0.010), ("dx=0.005 m", 0.005))


def _row_md(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header, rows) -> str:
    out = [_row_md(header), _row_md(["---"] * len(header))]
    out += [_row_md(r) for r in rows]
    return "\n".join(out)


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:+.2f} %"


def _pct_or_na(x) -> str:
    return "n/a" if x is None else _fmt_pct(x)


def main() -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    audit = gate.audit()
    period = audit["period"]["period_used"]

    # coverage of the *remaining* debt, per candidate resolution
    from tensorsph.fsi2_turek_hron import FSI2Case

    cov_rows, cov_cycles = [], []
    for label, dx in RESOLUTIONS:
        case = FSI2Case(dx=dx)
        dt = case.dt()
        n_amp = int(np.ceil(gate.MIN_CYCLES_AMPLITUDE * period / dt))
        n_stat = int(np.ceil(gate.MIN_CYCLES_STATISTICS * period / dt))
        n_fluid = int(round(case.channel_length / dx) * round(case.channel_height / dx))
        cov_rows.append([label, f"{dt:.3e}", n_amp, n_stat, n_fluid])
        cov_cycles.append((label, dt))

    # json artifact
    for directory in (ART, DOCS):
        (directory / "parameter_gate.json").write_text(json.dumps(audit, indent=1) + "\n")

    # ---------------------------------------------------------------- figure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    ax = axes[0]
    sources = [
        ("survey table", audit["matrix"]["survey"]),
        ("FSI2Case defaults", audit["matrix"]["case_defaults"]),
        ("archived upstream", audit["matrix"]["archived_upstream"]),
    ]
    group_names = ["normalised_stiffness", "density_ratio", "poisson_s"]
    width = 0.26
    xs = np.arange(len(group_names))
    for k, (label, block) in enumerate(sources):
        vals = []
        for name in group_names:
            entry = next((c for c in block["gate"]["checks"] if c["name"] == name), None)
            vals.append(np.nan if entry is None or "rel_error" not in entry
                        else 100.0 * entry["rel_error"])
        ax.bar(xs + (k - 1) * width, vals, width, label=label)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhspan(-2.0, 2.0, color="g", alpha=0.12, label="identity tolerance (±2 %)")
    ax.set_xticks(xs)
    ax.set_xticklabels([g.replace("_", "\n") for g in group_names], fontsize=8)
    ax.set_ylabel("relative error vs declared target  [%]")
    ax.set_title("(a) declared benchmark numbers vs the declared target", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1]
    labels = [c[0] for c in cov_cycles]
    cycles_per_10k = [1e4 * c[1] / period for c in cov_cycles]
    ax.bar(labels, cycles_per_10k, color="tab:blue")
    ax.axhline(gate.MIN_CYCLES_AMPLITUDE, color="r", ls="--",
               label=f"amplitude gate ({gate.MIN_CYCLES_AMPLITUDE:.0f} cycles)")
    ax.axhline(gate.MIN_CYCLES_STATISTICS, color="darkred", ls=":",
               label=f"statistics gate ({gate.MIN_CYCLES_STATISTICS:.0f} cycles)")
    ax.set_yscale("log")
    ax.set_ylabel("response cycles per 10 000 steps")
    ax.set_title(f"(b) time coverage at the measured period {period:.3f} s", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DOCS / "fig_parameter_gate.png", dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------- document
    m = audit["matrix"]
    checks_rows = []
    for src_key, src_label in (("survey", "survey doc table"),
                               ("case_defaults", "FSI2Case defaults"),
                               ("declared_target", "declared dimensionless target"),
                               ("archived_upstream", "archived upstream fsi2.h")):
        block = m[src_key]
        for c in block["gate"]["checks"]:
            if c["status"] == "not_run":
                got, rel = "—", "not run"
            else:
                got, rel = f"{c['computed']:.6g}", _pct_or_na(c["rel_error"])
            checks_rows.append([src_label, block["class"], c["name"], got, rel,
                                c["status"]])

    cand = audit["candidates"]
    cand_rows = []
    for key in ("paper_target", "upstream_consistent"):
        c = cand[key]
        cand_rows.append([key, c["class"], f"{c['u_mean']:.3f}", f"{c['u_max']:.3f}",
                          f"{c['mu_f']:.3f}", f"{c['beam_E']:.3e}",
                          f"{c['rho_s_over_rho_f']:.2f}", f"{c['Ae']:.4g}",
                          f"{c['Re']:.1f}", f"{c['slenderness']:.2f}"])

    per = audit["period"]
    probe = audit["coverage_probe_40_steps"]
    sens = audit["coverage_sensitivity"]

    sim_rows = []
    for key in ("paper_target", "upstream_consistent"):
        case = FSI2Case(
            rho0=cand[key]["rho_f"], viscosity=cand[key]["mu_f"],
            inlet_u_max=cand[key]["u_max"], beam_E=cand[key]["beam_E"],
            beam_rho=cand[key]["rho_s"], beam_nu=cand[key]["poisson_s"],
        )
        upstream_groups = {k: v for k, v in gate.oss_row().items()
                           if k != "U_f_scaled"}
        for tgt_key, tgt in (("declared target", dict(BENCHMARK_FSI2)),
                             ("upstream groups", upstream_groups)):
            rep = similarity_report(case, target=tgt)
            sim_rows.append([
                key, tgt_key,
                _pct_or_na(next(g["rel_error"] for g in rep["groups"]
                                if g["name"] == "Ae")),
                _pct_or_na(next(g["rel_error"] for g in rep["groups"]
                                if g["name"] == "rho_s_over_rho_f")),
                ", ".join(rep["failed"]) if rep["failed"] else "none",
            ])

    md = f"""# FSI2 parameter and time-coverage checks

The canonical material groups agree with the archived SPHinXsys material inputs. The geometric comparison must also account for channel length. The historical survey and the solver defaults remain in the table for reproducibility. [Dimensional inputs and reference units](FSI2_REFERENCE_CORRECTION.md)

{_table(["Source", "Evidence", "Check", "Value", "Relative error", "Status"], checks_rows)}

## Dimensional reconstruction

{_table(["Source", "Evidence", "Mean speed (m/s)", "Maximum speed (m/s)", "Dynamic viscosity (Pa s)", "E (Pa)", "Density ratio", "Ae", "Re", "L/t"], cand_rows)}

{_table(["Material setup", "Target", "Ae error", "Density ratio error", "Failed groups"], sim_rows)}

## Measurement window

The upstream time series gives an estimated period of {period:.4f} s after rescaling to the probe inlet speed. The 40-step probe covers {probe['cycles']:.4f} estimated cycles. The amplitude criterion requires {gate.MIN_CYCLES_AMPLITUDE:g} cycles.

{_table(["Resolution", "Time step (s)", "Steps for amplitude", "Steps for statistics", "Estimated fluid particles"], cov_rows)}

![Material consistency and time coverage](fig_parameter_gate.png)
"""
    (DOCS / "PARAMETER_TABLE_INTEGRITY.md").write_text(md)
    return audit


if __name__ == "__main__":
    out = main()
    print(json.dumps({k: out[k] for k in ("period", "coverage_probe_40_steps")},
                     indent=1))
    print("wrote artifacts/xval_fsi2/parameter_gate.json, "
          "docs/xval_fsi2/PARAMETER_TABLE_INTEGRITY.md, "
          "docs/xval_fsi2/fig_parameter_gate.png")