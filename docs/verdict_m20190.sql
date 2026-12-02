-- m29236 board audit — verdict for m20190 CASE-SPH-LAKE-AT-REST (TensorSPH)
-- Referee: feature_ledger id=533 (tolerance=machine precision) + tensor_case_pool id=191
--          (tol_policy=machine precision, status=dispatched); tensor_benchmark_cases: 0 rows.
-- Audit re-ran the benchmark at exact commit 7b825e3c tree state: 4/4 cases
-- bit-identical to committed report.json, all FAIL vs 1e-10.
INSERT INTO tensor_maturity_verdicts
  (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
  'TensorSPH',
  'm20190 CASE-SPH-LAKE-AT-REST',
  29236,
  2,
  '{
    "impl_files": "src/tensorsph/droplet_impact.py @7b825e3c (branch agent/m20190, NOT in origin/main): Config.equilibrium_level, hydrostatic_pressure(), equilibrium_wall_mass(), rhs() perturbation-pressure p~=p-p_h; +84 lines",
    "entry": "benchmarks/case_lake_at_rest/run.py @7b825e3c (branch agent/m20190)",
    "run_artifacts": "benchmarks/case_lake_at_rest/report.json @7b825e3c; audit re-run at 7b825e3c tree state (torch 2.7.1 CPU, ~7 s): 4/4 cases bit-identical to committed (drift_max 0.3200194836/0.2628998160/0.0399739295/0.0388722233), all pass_machine_prec=false",
    "tests": "none (commit 7b825e3c contains no test files)",
    "integration_callers": "none in origin/main (equilibrium_level absent from main src/tensorsph/droplet_impact.py; branch not merged, not on GitHub; result.head_commit=NULL)",
    "benchmark": "tensor_benchmark_cases: 0 rows for anchor_slug=CASE-SPH-LAKE-AT-REST; tensor_case_pool id=191 tol_policy=machine precision status=dispatched; feature_ledger id=533 acceptance tolerance=machine precision status=open; got: wb drift_max 3.887% (dx=0.02) / 3.997% (dx=0.025), shipped 26.290%/32.002% vs ref analytic identity u=0,eta=H,p=rho0*g*(H-y) at tol 1e-10 -> 4/4 FAIL (8-12 orders of magnitude over)",
    "repro_cmd": "git archive 7b825e3c src benchmarks/case_lake_at_rest | tar -x -C <dir> && cd <dir> && python3 benchmarks/case_lake_at_rest/run.py (executed by this audit; deterministic; report.json identical to committed excl wall_seconds)",
    "external_anchor": "analytic identity (no experimental anchor required); citations in delivery: LeVeque 1998 JCP 146:346-365; Adami/Hu/Adams 2012 JCP 231:7057-7075",
    "verdict_note": "L2: real input->compute->output well-balanced WCSPH mode, end-to-end, bit-reproducible, ~8x drift reduction vs shipped. L3 denied (not in main, not on GitHub, zero callers); L4 denied (benchmark 4/4 FAIL vs registered machine-precision tolerance, no registry row, no tests); L5 denied (L4 prerequisite unmet). Precedent: m16214 board audit (same structure -> L2). Mission status=succeeded is dev_acceptance auto-approval decoupled from the benchmark referee; delivery doc itself declares honest FAIL (docs/case_sph_lake_at_rest.md sec 6.4)."
  }'::jsonb,
  'board-audit'
)
ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET
  mission_id = EXCLUDED.mission_id,
  level = EXCLUDED.level,
  evidence = EXCLUDED.evidence,
  gate_state = 'pending',
  gate_level = NULL,
  gate_note = NULL,
  created_at = now()
RETURNING id, repo, scope, mission_id, level, verdict_by, gate_state;
