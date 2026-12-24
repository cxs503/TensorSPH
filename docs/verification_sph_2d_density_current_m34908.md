# SPH-2D-DENSITY-CURRENT — round 3 (solver fix, requeue): honest-FAIL

Mission 34908 · repo TensorSPH · branch agent/m34908 · 2026-12-24

**Verdict: FAIL.** Head speed vs Benjamin (1968) is 1.5–6× too fast at every
resolution, the run is non-reproducible across cluster nodes, and the finest
rung (H/dx=16) crashes with a glibc heap error. The round-2 two-fluid WCSPH
fix is merged but insufficient. No reference value, tolerance, or test was
modified.

## ① Problem and reference

2-D lock-exchange gravity current in a closed channel (H = 0.1 m, L = 2.5 m):
heavy fluid (rho1 = 1000 kg/m3) of height h = 0.05 m released under light
fluid (rho2 = 500 kg/m3) at a gate x = L/2. The front speed must match the
Benjamin (1968) closed form

    U = sqrt( g' h (H-h) / (H+h) ),   g' = g (rho1-rho2)/rho1

Reference (independent evaluation, four-way cross-check of the arithmetic):
g' = 9.81 * 0.5 = 4.905 m/s2; U_ref = sqrt(4.905 * 0.05 * 0.05 / 0.15) =
**0.28592 m/s**; Fr_ref = U/sqrt(g' h) = sqrt((H-h)/(H+h)) = **0.57735**.
Source: Benjamin, "Gravity currents and related phenomena", J. Fluid Mech.
31:209-248 (1968). Tolerance: rel_tol = 10 % on front speed at every
resolution of the ladder {8, 12, 16}.

## ② Method and implementation

Solver: WCSPH core of `tensorsph.droplet_impact` (Tait EOS, cubic-spline
kernel h = 1.3 dx, symplectic-Euler, static wall lattice with 3 layers,
Verlet-skin pair cache). Round-2 fix (merged, commit 9e1e7b16): per-particle
reference density `rho0_field` (light fluid no longer clamped to zero
pressure) + per-wall-particle mass `wall_mass_field` (wall does not inflate
the light fluid's summation density). Particle masses calibrated to the
lattice kernel sum so each fluid starts at exactly its rest density with zero
spurious pressure.

Round-3 case changes (uncommitted at start of this round, kept): t_end
3.0 -> 0.8 s (cluster budget; the front is in its steady regime well before
lock depletion), fixed measurement window [0.2, 0.6] s (reproducible),
max_courant 0.8 -> 0.9.

Front readout: 99th percentile of heavy-particle x, slope of x_f(t) in the
window (least squares, R2 reported).

## ③ Parameters

| quantity | value |
|---|---|
| H, h | 0.1 m, 0.05 m |
| L (channel) | 2.5 m |
| rho1, rho2 | 1000, 500 kg/m3 |
| g | 9.81 m/s2 |
| c0, gamma | 20 m/s, 7 |
| t_end | 0.8 s |
| resolutions H/dx | 8, 12, 16 |
| dt rule | max_courant * (1.3 dx) / c0 = 1.17 dx/c0 |
| window | [0.2, 0.6] s |
| compute | cluster jobs cj15102 (n330), cj15116 (m22), 8 cores |

## ④ ref vs got

| resolution | U_ref (m/s) | U got (m/s) | rel err | within 10 % |
|---|---|---|---|---|
| 8  (cj15116, m22) | 0.28592 | 0.39359 | 37.7 % | ✗ |
| 12 (cj15116, m22) | 0.28592 | 0.42118 | 47.3 % | ✗ |
| 16 | 0.28592 | — (crash) | — | ✗ |
| 8  (cj15102, n330) | 0.28592 | 1.76815 | 518 % | ✗ |
| 12 (cj15102, n330) | 0.28592 | 0.58396 | 104 % | ✗ |

Fr inherits the speed error (Fr = U/sqrt(g' h)): 0.78 / 0.85 vs 0.57735.

**Is the key quantity within 3 %? No** — worst case is 47.3 % (r12, m22) and
up to 518 % (r8, n330); the quantity is not even stable across nodes.

## ⑤ Convergence / sensitivity (diagnostic)

1. **No convergence, wrong direction.** r8 (0.394) is *faster* than r12
   (0.421 is slower than the n330 r8 value 1.768); the ladder does not
   approach U_ref from either side. A resolved lock-exchange front should
   converge to 0.286 m/s; it does not.
2. **Node sensitivity (non-determinism).** Identical code + params give
   r8 U = 1.768 m/s on n330 vs 0.394 m/s on m22 (4.5× spread). The measured
   speed is not a stable quantity of the current implementation.
3. **Trajectory shape (r12, m22).** x_f(t) is smooth and ~0.42 m/s from
   t = 0 to 0.62 s (1.5× U_ref), then the 99th-percentile front *jumps* from
   x = 1.51 m to the right wall x = 2.50 m between t = 0.64 and 0.68 s
   (local speed 10–15 m/s) and sticks there. The window [0.2, 0.6] sits
   before the jump, so the 47 % error is a genuine speed bias, not a
   readout artifact of the jump — but the jump shows the state is unstable.
4. **r16 crash.** `double free or corruption (!prev)` (glibc) at the finest
   rung; the node had 969 GB RAM free, so this is heap corruption, not
   memory pressure.

## ⑥ Failure modes, root-cause hypotheses, artifacts

Defects (all open):

1. **Speed bias (physics).** The light fluid does not build up enough return
   pressure to establish the exchange: the heavy front runs ~1.5× U_ref in
   the measured window and, once the return flow should dominate, the state
   destabilises and the front detaches to the wall. The round-2
   per-particle-reference fix is necessary but not sufficient.
2. **Time-step rule.** `dt = max_courant * (h_factor dx) / c0` uses the
   *smoothing length* (1.3 dx), giving an effective Courant number 1.17 > 1
   on dx/c0. Suspected contributor to the detachment instability; not yet
   tested (would need a re-run).
3. **Non-determinism across nodes** for identical inputs (thread-order /
   reduction-order effects in the pair-list build or force reduction).
4. **Heap corruption at r16** (glibc double-free). Pure-torch code path;
   trigger is resolution-dependent.

What was excluded this round: reference-value error (U_ref re-evaluated
independently, 0.28592 m/s confirmed); tolerance/test tampering (none);
window-placement bias (window precedes the instability; bias is present in
the smooth part of the trajectory).

Next-round suggestions (cheapest first): (a) set dt from the particle
spacing, dt = max_courant * dx / c0, and re-run the ladder; (b) pin the
threading (single-thread torch) to test the non-determinism hypothesis;
(c) add a max-speed / front-velocity guard that fails the run instead of
letting particles detach; (d) bisect the r16 crash with a short r16 run
(t_end = 0.2 s).

Artifacts: `benchmarks/SPH-2D-DENSITY-CURRENT/{case.json,run.py,
verdict.json,out/results.json}`, `tests/test_two_fluid_wcsph.py` (round-2
regression, still passing), cluster logs `cluster/jobs/cj15102.log`,
`cluster/jobs/cj15116.log`, fetched results `/tmp/cj15116/.../out/
results_r8_r12.json`.

Ecosystem friction: knowledge-base three-checks (knowledge_base /
negative_knowledge_ledger / oss_solutions) were not reachable from this
worktree (no psql, ship API has no such endpoint); cluster `fetch` needed
the `cluster_exec.py` CLI (the tool wrapper only returns a hint); the first
cluster submission silently "succeeded" with rc=0 while the command failed
(`cd` to a local-only path) — the job log is the only truth.
