#!/usr/bin/env python3
"""Generate the SPH-BURGERS-1D-VISCOUS report figure: computed profile vs
the exact Cole-Hopf tanh solution at the three resolutions (mission 30896).
Reads results.json (written by run.py) -- zero hand-copied numbers.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

U, NU = 1.0, 0.01


def tanh_profile(x):
    return -U * np.tanh(U * x / (2.0 * NU))


def main():
    res = json.load(open(HERE / "results.json"))
    per = res["per_resolution"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, pr in zip(axes, per):
        dx = pr["dx"]
        xg = np.array(pr["x_grid"])
        prof = np.array(pr["profile"])
        ref = tanh_profile(xg)
        l2 = pr["l2_rel_error_0_to_0.1"]
        ax.plot(xg, prof, "o-", ms=3, lw=1.2,
                label=f"SPH (dx={dx}, hf=0.7)")
        ax.plot(xg, ref, "-", lw=1.5, color="k",
                label="exact tanh (Cole-Hopf)")
        ax.axvline(0.010986, color="r", ls=":", lw=1,
                   label="x$_{1/2}$=0.010986")
        ax.axhline(-0.5 * U, color="r", ls=":", lw=0.8)
        ax.set_title(f"dx={dx}\nL2[0,0.1]={l2 * 100:.2f}%")
        ax.set_xlabel("x [m]")
        ax.legend(fontsize=8, loc="lower left")
        ax.set_xlim(-0.05, 0.05)
    axes[0].set_ylabel("u [m/s]")
    fig.suptitle("SPH-BURGERS-1D-VISCOUS (m30896): steady viscous-shock "
                 "profile vs exact tanh solution")
    fig.tight_layout()
    out = HERE / "fig_burgers_profile.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
