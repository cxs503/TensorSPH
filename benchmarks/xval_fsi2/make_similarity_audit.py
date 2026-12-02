"""Similarity + reference audit for the Turek-Hron FSI2 anchor.

Generates, with no hand-copied numbers:

* ``docs/xval_fsi2/assets/fig_fsi2_reference_tip.png``  -- the three archived
  SPHinXsys tip-position records in physical units against the benchmark band,
* ``docs/xval_fsi2/assets/fig_fsi2_similarity_groups.png`` -- the dimensionless
  groups of the benchmark / OSS / this repo's default / corrected case, with the
  expected tip amplitude each one implies,
* ``docs/xval_fsi2/assets/similarity_audit_results.json`` -- every number used
  by the report,
* ``docs/xval_fsi2/SIMILARITY_AND_REFERENCE_AUDIT.md`` -- the audit page.

Run:  python benchmarks/xval_fsi2/make_similarity_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tensorsph import fsi2_reference as ref  # noqa: E402
from tensorsph import fsi2_similarity as sim  # noqa: E402
from tensorsph.fsi2_turek_hron import FSI2Case  # noqa: E402

ASSETS = ROOT / "docs" / "xval_fsi2" / "assets"
DOC = ROOT / "docs" / "xval_fsi2" / "SIMILARITY_AND_REFERENCE_AUDIT.md"

#: One stored sample = one upstream ``output_interval`` (fsi2.cpp:192) = 1.0
#: scaled time = 0.1 s physical (length scale 10 at equal velocity).
SAMPLE_DT_PHYSICAL = 1.0 / ref.LENGTH_SCALE


def collect():
    bundle = ref.bundle()
    default = FSI2Case()
    corrected = sim.similarity_corrected_case(U_mean=0.2)
    out = {
        "bundle": bundle,
        "default_case": {
            "groups": sim.dimensionless_groups(default),
            "report": sim.similarity_report(default),
            "consequence": sim.amplitude_scaling_consequence(default),
            "beam_E": default.beam_E,
            "u_mean": 2.0 / 3.0 * default.inlet_u_max,
        },
        "corrected_case": {
            "groups": sim.dimensionless_groups(corrected),
            "report": sim.similarity_report(corrected),
            "consequence": sim.amplitude_scaling_consequence(corrected),
            "beam_E": corrected.beam_E,
            "viscosity": corrected.viscosity,
            "u_mean": 2.0 / 3.0 * corrected.inlet_u_max,
        },
        "oss_case": dict(sim.OSS_FSI2_CASE),
        "benchmark": dict(sim.BENCHMARK_FSI2),
        "benchmark_tip": dict(ref.BENCHMARK_TIP),
        "sample_dt_physical": SAMPLE_DT_PHYSICAL,
    }
    return out


def fig_reference_tip(bundle):
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    colors = {"0": "#1f77b4", "4": "#ff7f0e", "9": "#2ca02c"}
    for run, color in colors.items():
        _, pos = ref.load_tip_series(run)
        t = np.arange(pos.shape[0]) * SAMPLE_DT_PHYSICAL
        axes[0].plot(t, pos[:, 1] / ref.LENGTH_SCALE, color=color, lw=1.0,
                     label=f"SPHinXsys Run_{run}")
        axes[1].plot(t, pos[:, 0] / ref.LENGTH_SCALE, color=color, lw=1.0,
                     label=f"SPHinXsys Run_{run}")
    y0 = 0.2  # beam-free-stream tip ordinate [m]
    band = ref.BENCHMARK_TIP["tip_y_amplitude"]
    axes[0].axhspan(y0 - band, y0 + band, color="#d62728", alpha=0.25,
                    label="Turek-Hron FSI2 tip-y band")
    axes[0].set_ylabel("tip $y$ [m]")
    axes[1].set_ylabel("tip $x$ [m]")
    axes[1].set_xlabel("physical time [s]  (one stored sample = 0.1 s)")
    axes[0].set_title("Archived SPHinXsys test_2d_fsi2 records vs the FSI2 benchmark band")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    path = ASSETS / "fig_fsi2_reference_tip.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fig_similarity_groups(data):
    labels = ["Turek-Hron\nFSI2 target", "SPHinXsys\nfsi2.h", "TensorSPH\ndefault",
              "TensorSPH\nsimilarity-corrected"]
    ae = [data["benchmark"]["Ae"], data["oss_case"]["Ae"],
          data["default_case"]["groups"]["Ae"], data["corrected_case"]["groups"]["Ae"]]
    ratios = [1.0, 1.0,
              data["default_case"]["consequence"]["tip_amplitude_ratio"],
              data["corrected_case"]["consequence"]["tip_amplitude_ratio"]]
    amps = np.array(ratios) * ref.BENCHMARK_TIP["tip_y_amplitude"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    x = np.arange(len(labels))
    axes[0].bar(x, ae, color=["#333333", "#9467bd", "#d62728", "#2ca02c"])
    axes[0].set_yscale("log")
    axes[0].axhline(data["benchmark"]["Ae"], color="k", ls="--", lw=1.0)
    axes[0].set_ylabel("$Ae = E/(\\rho U^2)$")
    axes[0].set_title("stiffness group")
    axes[1].bar(x, amps * 1e3, color=["#333333", "#9467bd", "#d62728", "#2ca02c"])
    axes[1].axhspan(ref.BENCHMARK_TIP["tip_y_amplitude"] * 1e3 * 0.85,
                    ref.BENCHMARK_TIP["tip_y_amplitude"] * 1e3 * 1.15,
                    color="#d62728", alpha=0.2, label="+/-15 % gate")
    axes[1].set_ylabel("expected tip $y$ amplitude [mm]")
    axes[1].set_title("first-order consequence (tip amp ~ 1/Ae)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    path = ASSETS / "fig_fsi2_similarity_groups.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fmt_groups(report):
    lines = ["| group | value | FSI2 target | rel. error | consumed by rod model |",
             "|---|---|---|---|---|"]
    for g in report["groups"]:
        consumed = "no (informational)" if g["name"] in sim.NOT_CONSUMED else "yes"
        lines.append(
            f"| `{g['name']}` | {g['value']:.6g} | {g['target']:.6g} | "
            f"{100 * g['rel_error']:+.2f} % | {consumed} |")
    return "\n".join(lines)


def fmt_tip_table(bundle):
    lines = ["| run | samples | mean tip x [m] | mean tip y [m] | tip x amp [m] | tip y amp [m] |",
             "|---|---|---|---|---|---|"]
    for run, r in bundle["runs"].items():
        lines.append(f"| Run_{run} | {r['n_samples']} | {r['x_mean']:.4f} | {r['y_mean']:.4f} | "
                     f"{r['tip_x_amplitude']:.4f} | {r['tip_y_amplitude']:.4f} |")
    return "\n".join(lines)


def fmt_gate(gate):
    lines = ["| quantity | reference [m] | OSS record [m] | rel. error | <15 % | <3 % |",
             "|---|---|---|---|---|---|"]
    for r in gate["rows"]:
        lines.append(f"| {r['quantity']} | {r['reference']:.4f} | {r['computed']:.4f} | "
                     f"{100 * r['rel_error']:+.2f} % | {'PASS' if r['pass_15'] else 'FAIL'} | "
                     f"{'PASS' if r['pass_3'] else 'FAIL'} |")
    return "\n".join(lines)


def write_doc(data, fig_tip, fig_groups):
    b = data["bundle"]
    DOC.write_text(f"""# FSI2 material and response audit

The dimensional comparison uses the canonical 2.5 m channel and the published FSI2 half ranges. The archived SPHinXsys record uses a shorter channel. [Material decks, response units and reference hashes](FSI2_REFERENCE_CORRECTION.md)

## Historical TensorSPH material defaults

{fmt_groups(data['default_case']['report'])}

## Canonical materials at {data['corrected_case']['u_mean']} m/s

{fmt_groups(data['corrected_case']['report'])}

![Normalized stiffness and static scaling estimate](assets/{fig_groups.name})

## Archived upstream tip records

{fmt_tip_table(b)}

{fmt_gate(b['tip_gate'])}

![Physical tip histories](assets/{fig_tip.name})

The archived mean viscous force in the streamwise direction converts to {b['viscous_force_physical'][0]:.4f} N/m. Its coefficient is {b['viscous_Cd'][0]:.5f}. The whole-body drag reference includes pressure as well as viscous load. [Numerical results](assets/similarity_audit_results.json)
""")
    return DOC


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    data = collect()
    fig_tip = fig_reference_tip(data["bundle"])
    fig_groups = fig_similarity_groups(data)
    (ASSETS / "similarity_audit_results.json").write_text(
        json.dumps(data, indent=2, default=str))
    doc = write_doc(data, fig_tip, fig_groups)
    print("wrote", doc, fig_tip.name, fig_groups.name)
    print("gate:", data["bundle"]["tip_gate"]["passed_15"],
          "worst", round(data["bundle"]["tip_gate"]["worst_rel_error"], 3))


if __name__ == "__main__":
    main()