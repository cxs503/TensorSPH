

# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
def build_verdict(case, runs, refver, mission_id, round_no, rel_tol):
    """Assemble the machine-readable verdict (zero hand-typing)."""
    t_end = float(case["params"]["t_end"])
    U_ref = refver["U_ring_ref"]
    rcore_ref = refver["r_core_t_ref"]

    checks = []
    rel_errors = {}
    got = {}
    all_pass = True

    for run in runs:
        dx = run["dx"]
        # Ring propagation speed: (z_centre(t_end) - z_centre(0)) / t_end.
        s0 = run["samples"].get("0.0000")
        s1 = run["samples"].get(f"{t_end:.4f}")
        if s0 is None or s1 is None:
            # fall back to history endpoints
            h = run["history"]
            z0, z1 = h[0]["z_centre"], h[-1]["z_centre"]
            t1 = h[-1]["t"]
        else:
            z0, z1 = s0["z_centre"], s1["z_centre"]
            t1 = t_end
        U_meas = (z1 - z0) / t1 if t1 > 0 else float("nan")
        U_err = abs(U_meas / U_ref - 1.0)
        U_pass = U_err <= rel_tol
        checks.append({
            "name": f"U_ring_dx_{dx}",
            "quantity": "ring_propagation_speed_U_ring",
            "measured": U_meas, "ref": U_ref,
            "rel_err": U_err, "rel_err_pct": 100.0 * U_err,
            "limit": rel_tol, "pass": U_pass,
        })
        got[f"U_ring_dx_{dx}"] = U_meas
        rel_errors[f"U_ring_dx_{dx}"] = U_err
        all_pass = all_pass and U_pass

        # Core radius at t_end.
        rcore_meas = s1["r_core_measured"] if s1 is not None else run["history"][-1]["r_core"]
        rcore_err = abs(rcore_meas / rcore_ref - 1.0)
        rcore_pass = rcore_err <= rel_tol
        checks.append({
            "name": f"r_core_t_end_dx_{dx}",
            "quantity": "core_radius_evolution_r_core_t",
            "measured": rcore_meas, "ref": rcore_ref,
            "rel_err": rcore_err, "rel_err_pct": 100.0 * rcore_err,
            "limit": rel_tol, "pass": rcore_pass,
        })
        got[f"r_core_dx_{dx}"] = rcore_meas
        rel_errors[f"r_core_dx_{dx}"] = rcore_err
        all_pass = all_pass and rcore_pass

    verdict = "PASS" if all_pass else "FAIL"
    notes = []
    if not all_pass:
        fail_checks = [c for c in checks if not c["pass"]]
        notes.append(f"{len(fail_checks)} check(s) failed tolerance {rel_tol*100:.0f}%")
        for fc in fail_checks[:6]:
            notes.append(f"  {fc['name']}: rel_err={fc['rel_err_pct']:.2f}%")
    return {
        "mission_id": mission_id,
        "round": round_no,
        "verdict": verdict,
        "primary_arm": "A_isph_projection_3d",
        "ref": {
            "ring_propagation_speed_U_ring": U_ref,
            "core_radius_evolution_r_core_t": rcore_ref,
        },
        "got": got,
        "rel_error": rel_errors,
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": "ring_propagation_speed_U_ring"},
        "checks": checks,
        "notes": " ".join(notes) if notes else "All checks passed.",
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=str,
                   default=str(Path(__file__).resolve().parent / "case.json"))
    p.add_argument("--L-over-dx", type=int, nargs="+", default=None)
    p.add_argument("--t-end", type=float, default=None)
    p.add_argument("--out", type=str, default="benchmarks/SPH-VORTEX-RING-3D/out")
    p.add_argument("--shifting", type=float, default=0.3)
    p.add_argument("--mission-id", type=str, default="m33118")
    p.add_argument("--round", type=int, default=1)
    args = p.parse_args(argv)

    case = json.loads(Path(args.case).read_text())
    par = case["params"]
    L = float(par["L"])
    nu = float(par["nu"])
    r0 = float(par["r0"])
    rho0 = float(par["rho0"])
    Gamma = float(par["Gamma"])
    R = float(par["R_ring"])
    t_end = args.t_end if args.t_end is not None else float(par["t_end"])
    box = L
    resolutions = args.L_over_dx if args.L_over_dx else par["resolutions_L_over_dx"]
    rel_tol = float(case["tolerance"]["rel_tol"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t_wall = time.time()
    refver = reference_verification(R, r0, Gamma, nu, t_end)
    print(f"Reference verification: {json.dumps(refver, indent=2)}")

    sample_times = [0.0, t_end]
    runs = []
    for N in resolutions:
        dx = box / N
        print(f"Running resolution L/dx={N}, dx={dx:.6f} m ...", flush=True)
        run = run_arm(dx, R=R, r0=r0, Gamma=Gamma, nu=nu, box=box, rho0=rho0,
                      t_end=t_end, sample_times=sample_times,
                      shifting=args.shifting)
        runs.append(run)
        print(f"  particles={run['particles']}, steps={run['steps']}, "
              f"dt={run['dt']:.3e}, wall={run['wall_seconds']:.1f}s", flush=True)

    verdict = build_verdict(case, runs, refver,
                            mission_id=args.mission_id, round_no=args.round,
                            rel_tol=rel_tol)
    results = {
        "case": case["code"],
        "mission_id": args.mission_id,
        "params": {"L": L, "nu": nu, "r0": r0, "rho0": rho0,
                   "Gamma": Gamma, "R_ring": R, "t_end": t_end,
                   "resolutions_L_over_dx": resolutions,
                   "shifting": args.shifting},
        "reference_verification": refver,
        "runs": runs,
        "verdict": verdict,
        "environment": {"python": platform.python_version(),
                        "torch": torch.__version__,
                        "threads": torch.get_num_threads()},
        "wall_seconds": time.time() - t_wall,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str))
    print(json.dumps({k: v for k, v in verdict.items()
                      if k in ("verdict", "primary_arm", "rel_error", "notes")},
                     indent=2))
    print(f"Output directory: {out} (exists={out.exists()})")
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
