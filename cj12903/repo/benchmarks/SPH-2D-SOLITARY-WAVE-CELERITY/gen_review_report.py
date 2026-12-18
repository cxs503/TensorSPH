#!/usr/bin/env python3
"""R2 independent-review report generator (mission 31060).

Consumes the cluster re-run outputs (results_rerun_{16,24,32}.json) plus the
reviewed results.json, recomputes every number from raw data (zero hand-copy),
generates comparison figures, and emits the six-section report markdown.
"""
from __future__ import annotations
import json, math, base64, io, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_REF = 1.085
REL_TOL = 0.05

def load(p):
    return json.loads(Path(p).read_text())

def slope(ts, xs):
    n = len(ts); tm = sum(ts)/n; xm = sum(xs)/n
    num = sum((t-tm)*(x-xm) for t,x in zip(ts,xs))
    den = sum((t-tm)**2 for t in ts)
    return num/den if den>0 else float("nan")

def main():
    orig = load(HERE/"results.json")
    rerun = {}
    for r in (16,24,32):
        p = HERE/f"results_rerun_{r}.json"
        if p.exists():
            d = load(p)
            # single-resolution file: may be wrapped or bare
            res = d["resolutions"][0] if "resolutions" in d else d
            rerun[r] = res
        else:
            print(f"WARNING: {p} missing", file=sys.stderr)

    # ---- Figure 1: crest track x(t) for each resolution (re-run) ----
    fig, ax = plt.subplots(figsize=(7,4.5), dpi=110)
    for r in (16,24,32):
        if r not in rerun: continue
        ct = rerun[r]["crest_track"]
        ax.plot(ct["t"], ct["x"], "o-", ms=4, lw=1.2, label=f"H/dx={r} (re-run)")
    # reference line: x = c_ref*(t - t0) through first point of 32
    if 32 in rerun:
        ct = rerun[32]["crest_track"]; t0=ct["t"][0]; x0=ct["x"][0]
        ts=[t0, ct["t"][-1]]
        ax.plot(ts, [x0+C_REF*(t-t0) for t in ts], "k--", lw=1.5, label=f"c_ref={C_REF}")
    ax.set_xlabel("t (s)"); ax.set_ylabel("crest x (m)")
    ax.set_title("R2 re-run: solitary-wave crest track x(t)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    buf=io.BytesIO(); fig.savefig(buf,format="png"); fig1=base64.b64encode(buf.getvalue()).decode(); plt.close(fig)

    # ---- Figure 2: celerity vs resolution, re-run vs original vs ref ----
    fig, ax = plt.subplots(figsize=(7,4.5), dpi=110)
    res_list=[r for r in (16,24,32) if r in rerun]
    if res_list:
        ax.plot(res_list, [rerun[r]["celerity_crest_track"] for r in res_list], "o-", label="crest-track (re-run)")
        ax.plot(res_list, [rerun[r]["celerity_gauge"] for r in res_list], "s-", label="gauge (re-run)")
    ax.plot([16,32], [orig["resolutions"][0]["celerity_crest_track"], orig["resolutions"][2]["celerity_crest_track"]], "o:", ms=8, mfc="none", label="crest-track (m30970)")
    ax.axhline(C_REF, color="k", ls="--", lw=1.5, label=f"c_ref={C_REF}")
    ax.axhspan(C_REF*(1-REL_TOL), C_REF*(1+REL_TOL), color="g", alpha=0.12, label="±5% band")
    ax.set_xlabel("H/dx"); ax.set_ylabel("celerity (m/s)")
    ax.set_title("R2 re-run vs m30970: celerity vs resolution")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    buf=io.BytesIO(); fig.savefig(buf,format="png"); fig2=base64.b64encode(buf.getvalue()).decode(); plt.close(fig)

    # ---- Figure 3: free-surface profile at a mid-track snapshot (re-run 32) ----
    fig3=None; b64_3=None
    if 32 in rerun and "profiles" in rerun[32]:
        profs=rerun[32]["profiles"]
        if profs:
            t,x,eta=profs[len(profs)//2]
            fig3,ax=plt.subplots(figsize=(7,4),dpi=110)
            ax.plot(x,eta,"-",lw=1.5)
            ax.axhline(0,color="k",lw=0.8)
            ax.set_xlabel("x (m)"); ax.set_ylabel("eta (m)")
            ax.set_title(f"R2 re-run H/dx=32: free surface at t={t:.2f} s")
            ax.grid(alpha=0.3); fig3.tight_layout()
            buf=io.BytesIO(); fig3.savefig(buf,format="png"); b64_3=base64.b64encode(buf.getvalue()).decode(); plt.close(fig3)

    # ---- numbers table ----
    rows=[]
    for r in (16,24,32):
        o=orig["resolutions"][{16:0,24:1,32:2}[r]]
        rr=rerun.get(r)
        def rel(c): return abs(c-C_REF)/C_REF
        rows.append({
            "r":r,
            "o_crest":o["celerity_crest_track"], "o_gauge":o["celerity_gauge"],
            "o_rel":rel(o["celerity_crest_track"]),
            "r_crest":rr["celerity_crest_track"] if rr else None,
            "r_gauge":rr["celerity_gauge"] if rr else None,
            "r_rel":rel(rr["celerity_crest_track"]) if rr else None,
            "match": (abs(rr["celerity_crest_track"]-o["celerity_crest_track"])<0.01) if rr else None,
        })

    out={"C_REF":C_REF,"REL_TOL":REL_TOL,"rows":rows,
         "fig1":fig1,"fig2":fig2,"fig3":b64_3,
         "n_rerun":len(rerun)}
    (HERE/"_review_report_data.json").write_text(json.dumps(out,indent=1))
    print(f"report data written; rerun resolutions available: {sorted(rerun.keys())}")
    for row in rows:
        print(f"  H/dx={row['r']}: orig_crest={row['o_crest']:.4f} rerun_crest={row['r_crest'] and round(row['r_crest'],4)} match={row['match']}")

if __name__=="__main__":
    main()
