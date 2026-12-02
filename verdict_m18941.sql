-- Board-audit verdict for m18941: CASE-SPH-WEDGE-ENTRY-2D (round 2)
-- Audited by: board-audit (m29125)
-- Date: 2026-12-02
--
-- FINDINGS (evidence-graded):
-- 1. run_artifacts LOST: worktree /root/tp-agent/work/m18941 deleted (no such dir);
--    branch agent/m18941 NOT on GitHub (git ls-remote origin | grep m18941 = empty);
--    m18941 files (refine2.py, make_round2_report.py, test_wedge_round2.py,
--    docs/case_sph_wedge_entry_2d_round2_refine.md, docs/research_*.md,
--    docs/figures/round2_*.png, artifacts/oss_solutions_*.json) NOT on main,
--    NOT on any local branch, never committed anywhere.
-- 2. benchmark ref vs got: tensor_benchmark_cases WHERE anchor_slug='CASE-SPH-WEDGE-ENTRY-2D'
--    = 0 rows (no registered reference); tensorbench_results WHERE mission_id=18941 = 0 rows.
--    Self-reported got: Cp_peak 5.850 (-30.4%) @ dx=2mm c0/V=20; 10.360 (+23.3%) @ dx=4mm c0/V=20.
--    BOTH exceed the <15% tolerance in the feature ledger. Cross-check vs m17899 committed
--    artefact (docs/artifacts/case_sph_wedge_entry_2d_ensemble/ensemble_dx2mm_c0v20.json):
--    wagner_cp_max=8.4022, wagner_cp_centre=5.4414 -> the -30.4% is vs Wagner 8.40, consistent,
--    but still FAILS the <15% gate.
-- 3. repro_cmd NOT executable: code lost (no branch, no merge, no worktree).
-- 4. report: tensor_reports WHERE mission_id=18941 = 0 rows (agent self-admits
--    "报告 POST（无调用预算）... 均按未完成登记").
-- 5. oss_solutions WHERE feature_slug='CASE-SPH-WEDGE-ENTRY-2D' = 0 rows (选型沉淀 missing).
-- 6. feature_ledger CASE-SPH-WEDGE-ENTRY-2D status = open (not closed).
-- 7. fail_stage = wall_exhausted+forced_finish; server_quality_audit gate_valid=false,
--    key_present=false, gate_missing_warning=true.
--
-- LEVEL RATIONALE: L0 (documentation deliverable). The round-2 work was real per
-- self-report + cluster jobs cj2060-cj2063 (succeeded), but ALL code and artefacts are
-- lost and unverifiable (worktree deleted, branch never pushed, never merged), the
-- self-reported numbers FAIL the <15% tolerance, and there is no report / benchmark
-- registration / tensorbench_results. Nothing survives except the self-reported result
-- JSON in tensor_dev_missions. L2+ is not defensible because impl_files/entry/tests/
-- run_artifacts/repro_cmd all point to non-existent paths (gate machine-check will
-- reject). Honest low grade.

INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
    'TensorSPH',
    'm18941 CASE-SPH-WEDGE-ENTRY-2D',
    18941,
    0,
    '{
        "impl_files": "LOST: benchmarks/case_sph_wedge_entry_2d/refine2.py + make_round2_report.py not on main, not on any branch, worktree /root/tp-agent/work/m18941 deleted",
        "entry": "LOST: no accessible entry point (code never pushed/merged)",
        "run_artifacts": "LOST: worktree deleted; branch agent/m18941 absent from GitHub (git ls-remote); cj2061 artefact never fetched per self-report",
        "tests": "LOST: tests/test_wedge_round2.py not on main/any branch; self-reported 12 passed + 28 passed/1 skipped (test_wedge_entry.py is m17899-era, not m18941)",
        "integration_callers": "none",
        "benchmark": "tensor_benchmark_cases anchor CASE-SPH-WEDGE-ENTRY-2D = 0 rows; tensorbench_results mission 18941 = 0 rows; self-reported got Cp_peak 5.850 (-30.4%) dx2mm / 10.360 (+23.3%) dx4mm both FAIL <15% tolerance",
        "repro_cmd": "NOT executable: code lost",
        "external_anchor": "Zhao & Faltinsen 1993 J. Fluid Mech. 246:593 DOI:10.1017/s002211209300028x (30-deg deadrise, constant-velocity entry); m17899 artefact wagner_cp_max=8.4022 wagner_cp_centre=5.4414"
    }',
    'board-audit'
)
ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET
    level = EXCLUDED.level,
    evidence = EXCLUDED.evidence;
