# Similarity-corrected FSI2 run: the measurement that `SIMILARITY_AND_REFERENCE_AUDIT.md` left open

The historical density-ratio-one runs below use the former stiffness and reference values. For canonical FSI2 parameters, amplitudes, and force units see the [reference correction](FSI2_REFERENCE_CORRECTION.md).

**Anchor**: `XVAL-SPH-FSI2-BENCHMARK-AND-FORCE-FROM-FLUID`
**Mission**: m21375 · **Repo**: TensorSPH · **Branch**: `agent/m21375`
**Driver**: `benchmarks/xval_fsi2/run_similarity_corrected.py`
**Tests**: `tests/test_fsi2_similarity_corrected_run.py` (5 tests)

---

## 1. What hole this closes (and what it does not yet)

Two previous rounds end with the same explicit open item:

* `docs/xval_fsi2/SIMILARITY_AND_REFERENCE_AUDIT.md` §5, last row:
  *tip amplitude, similarity-corrected case | 0.0082 m | "by construction |
  group only, **not yet run**"*;
* `docs/xval_fsi2/COUPLED_BENCHMARK_REPORT.md` §5: *"❌ Full long-time
  integration (t_end = 10 s) — requires cluster submission"*, with the only
  executed probe being 40 steps (t ≈ 0.04 s).

That is a **measurement** gap, not a modelling gap: the similarity-corrected
case (`U_mean = 0.2 m/s`, `Re = 100`, `Ae = 5600`, `rho_s/rho_f = 1`,
`E = 2.24e5 Pa`) is the parameter point at which Turek-Hron amplitudes are
comparable at all, and it had never been integrated past the inlet ramp.

This round delivers the **instrument** for that measurement — a restartable
driver with predeclared gates — and starts the long integration on the
scheduler. The amplitude numbers themselves are **not** in this document yet;
see §6 for the honest status.

## 2. Why the run is expensive (the reason it was never done)

| quantity | value | consequence |
|---|---|---|
| beam first bending period | `1.8751²/(2π)·√(EI/ρA L⁴)` → **2.53 s** | ≥ 3 periods ⇒ `t_end ≥ 8 s` |
| acoustic time step `0.25 h/c0` | **1.04e-3 s** (dx = 0.02 m, c0 = 5 m/s) | ≈ 7 700 steps for 8 s |
| interface sub-iterations per step | 1 (machine-floor residual at start) → **15–20** once the interface is nonlinear | ≈ 0.9 s/step measured |
| wall clock for 8 s | ≈ 2 h single process | exceeds one queue slot → **checkpoint/resume required** |

The measurement window is therefore *predeclared* as
`t ≥ max(0, inlet_ramp_time) + 2·T₁ = 6.07 s` by default (`--t-measure-start`),
because half of the first beam period is still inlet ramp and a half-range
amplitude taken over less than one period is not an amplitude.

## 3. Predeclared decision, metric, thresholds, stopping rule

Fixed in the driver docstring and in the JSON payload **before** any result was
inspected:

* **Decision** — is the beam-tip amplitude of the similarity-corrected case
  within the owner 15 % standard of Turek-Hron FSI2?
* **Metric** — half-range `(max−min)/2` of `tip_x`, `tip_y` over the measurement
  window; physical units [m]; reference `fsi2_reference.BENCHMARK_TIP`
  (`tip_x = 0.0028 m`, `tip_y = 0.0082 m`).
* **Thresholds** — `|rel| ≤ 15 %` → `pass_15` (acceptance), `|rel| ≤ 3 %` →
  `pass_3` (reporting target).
* **Stopping rule** — integrate to `--t-end`; abort on a non-finite value or a
  coupling abort and report it. No threshold, window or resolution is retuned
  after seeing the result.
* **Similarity gate first** — the driver asserts
  `fsi2_similarity.similarity_report(case)["passed"]` before the first step, so
  a mis-parametrised case fails in milliseconds instead of after two hours.

## 4. What is verified this round

### 4.1 Instrument checks (all green)

```
python3 -m pytest tests/test_fsi2_similarity_corrected_run.py -q
5 passed in 10.94s
```

| test | invariant |
|---|---|
| `test_beam_first_frequency_matches_closed_form` | helper reproduces an independently typed `1.8751²/(2π)√(EI/ρA L⁴)`; `T₁ ∈ (1.5, 4) s` pins the window scale |
| `test_window_stats_half_range_and_start_cut` | half-range/mean on a synthetic sine, with the `t ≥ t_start` cut and the degenerate zero series (no NaN) |
| `test_dominant_frequency_recovers_injected_sine` | spectral read-out recovers 0.4 Hz to 5 % |
| `test_checkpoint_round_trip_is_exact` | checkpoint restores `beam_nodes`, `beam_vel`, `fluid_vel`, `state.time` **bitwise** — the property a chained run needs |
| `test_short_coupled_run_is_finite_and_advances_time` | 12 strong-coupling steps at dx = 0.05 m are finite, `state.time` advances by exactly `12·dt`, similarity gate passes |

### 4.2 Observed on the checks that concern the coupled path

The 40-step probe in `COUPLED_BENCHMARK_REPORT.md` reported the strong path as
"converged in 1 iteration/step". That is reproducible but only for the first
steps, and the reason is visible in the residual history: the interface
residual is at the machine floor there (`||r|| < 1e-12·L`), so the step exits
on `abs_tol`, not on a converged interface. Once the flow develops the same
case needs 15–20 IQN-ILS iterations per step (recorded in
`coupling_iterations`, 0.62 → 1.29e-4 residual reduction). Reading the early
"1 iteration" as evidence of a cheap strong coupling is what made the 8 s run
look affordable; it is not.

## 5. How to reproduce

```bash
# instrument tests
python3 -m pytest tests/test_fsi2_similarity_corrected_run.py -q

# short smoke (≈1 min, startup transient only -- not a physics result)
python3 benchmarks/xval_fsi2/run_similarity_corrected.py --dx 0.02 --t-end 0.06 \
    --t-measure-start 0.0 --tag smoke

# the measurement (chained; each chunk resumes from the checkpoint)
python3 benchmarks/xval_fsi2/run_similarity_corrected.py --dx 0.02 --t-end 8.0 \
    --ckpt artifacts/xval_fsi2/ckpt_dx0.02.pt --ckpt-every 100
python3 benchmarks/xval_fsi2/run_similarity_corrected.py --dx 0.02 --t-end 16.0 \
    --ckpt artifacts/xval_fsi2/ckpt_dx0.02.pt --ckpt-every 100 --resume
```

Outputs (program-generated, nothing hand-typed): `artifacts/xval_fsi2/
similarity_corrected_<tag>.{json,csv,npz}` — amplitudes, gate rows, per-step
`tip_x/tip_y/drag/lift/max_speed/coupling_iterations/coupling_residual`.

## 6. Error judgement — honest status

| quantity | reference | this round | relative error | < 3 % ? |
|---|---|---|---|---|
| `tip_x_amplitude` | 0.0028 m | **not measured** (8 s run queued) | — | **no basis** |
| `tip_y_amplitude` | 0.0082 m | **not measured** (8 s run queued) | — | **no basis** |
| drag mean / lift amplitude | 3.2 / 0.22 | **not measured** | — | **no basis** |

The only numbers produced so far are from the 0.06 s startup transient
(`tip_y = −1.9e-5 m`, gate `−99.93 %`): that is the inlet ramp, **not** a
physics result, and it must not be quoted as one. Status =
**WITHHELD**: the instrument is verified, the measurement is submitted as
cluster job **cj3392** (8 s ≈ 7 700 steps, 8 cores, checkpoint every 100 steps,
`artifacts/xval_fsi2/ckpt_dx0.02.pt`). A follow-up mission should
`run_compute(action="fetch", job_id="cj3392")`, then read the `.json` and only
then fill the three rows above — resuming from the checkpoint if the slot was
cut at the timeout.

## 7. Notes, limitations, scope

1. **Resolution.** `dx = 0.02 m` gives 5 particles across the cylinder diameter
   (`D = 0.1 m`). At `Re = 100` that under-resolves the attached boundary layer
   and the shedding wavelength; an amplitude within 15 % at this resolution
   would be a pleasant surprise, a large error would *not* by itself condemn the
   solver. The honest ladder (dx = 0.02 → 0.01 → 0.005) is what the checkpoint
   format now makes affordable; only the first rung is budgeted here.
2. **`rho_s/rho_f = 1` is the hard point.** Loose coupling at that ratio is
   known to produce unphysical displacement (0.56 m in the 40-step probe). Only
   `strong-iqn-ils` (or Aitken) is meaningful; the driver defaults to IQN-ILS.
3. **`--ratio 10` is a different physics problem.** The OSS regression point
   (`Ae = 1.4e3`, `rho_s/rho_f = 10`) is reachable for reproduction runs and is
   flagged in the payload; it must not be compared to `BENCHMARK_TIP`.
4. **Reference provenance.** `BENCHMARK_TIP`/`BENCHMARK_FORCES` are the
   repository's own quotation of Turek & Hron (2006); the paper has still not
   been consulted from this work tree (unchanged caveat 1 of the similarity
   audit). The ±15 % gate is only as good as that transcription.
5. **Checkpoint identity.** `--resume` refuses a checkpoint written with a
   different `dx`/`c0`/`ratio`/solver/u_mean (`checkpoint/case mismatch`), so a
   chained run cannot silently mix discretisations.
6. **Nothing in TensorPlatform or the ship platform was touched** (2026-11-02
   control order); all changes are inside `TensorSPH`.
## Restart verification

The driver interprets `--t-end` as the physical end time of the entire run. At dx = 0.05 m a four-step Aitken run and a two-step run restarted through step four produced identical time, tip, force, speed and iteration histories in the NPZ output. Checkpoints now include each inlet row's accumulated particle displacement. Older checkpoints omit these accumulators, so the next injection time after restarting can differ. Reproduce with `PYTHONPATH=src python -m pytest -q tests/test_fsi2_similarity_corrected_run.py`. This short comparison verifies restart continuity. The long-time tip and force comparison still requires a stationary window.

## Tip measurement window

The similarity driver checks the transverse tip's autocorrelation period against the configured Strouhal band and requires three measured cycles with a stationary amplitude envelope. It also checks the parameter groups, particle speeds, tip excursions and completion status before computing reference-relative errors.

In the archived 350-step coarse run, the last 70% of samples cover 0.2756–0.9100 s. The measured oscillation period is 0.4004 s, compared with a shedding band of 1.667–3.846 s at this velocity. The window contains 1.584 measured cycles and its amplitude grows by a factor of 2.075 between halves. The driver withholds tip accuracy for this window. [Archived history](viv_dx005_local_partial.json)

## Whole-body forces over the tip measurement window

The strong-coupling history records cylinder-plus-beam pressure forces from the fitted surface traction and viscous forces on both bodies. Add the two instantaneous contributions before computing means and half-ranges in the same physical interval as the beam-tip statistics. The `whole_body_forces` output contains forces in N/m and dimensionless Cd and Cl using 0.5 ρ U_mean² D. The historical `forces` output contains the beam pressure contribution in N/m. For a resumed checkpoint whose missing whole-body samples overlap the selected window, the result records incomplete coverage.

For the archived 350-step coarse transient, the 0.2756–0.9100 s window gives mean Cd = 26.2402 and Cl half-range = 201.7724 with a 2 N/m normalization. The period and stationarity checks above withhold accuracy assessment for this interval. [Original per-step loads](viv_dx005_local_partial.json)

## Matched SPHinXsys case at 20 mm particle spacing

For the upstream comparison use its normalized stiffness of 1400, solid/fluid density ratio of 10 and 1.1 m channel. Run `PYTHONPATH=src python benchmarks/xval_fsi2/run_oss_matched.py --dx .02 --t-end 9 --warmup 2.5`. All 8,654 steps completed at 0.00104 s per step. The window from 2.50016 to 9.00016 s contains 6,251 samples. Autocorrelation gives 1.68584 s and 3.856 cycles. The second half's transverse half-range is 1.291 times the first half's; the pre-existing upper stationarity limit is 1.25. The three block means are +19.42, −27.83 and −4.46 mm.

The transverse half-range over the whole window is 76.577 mm; the three independent upstream records span 76.830–82.724 mm. The axial half-range is 29.613 mm against 15.556–15.613 mm. The incomplete stationarity evidence withholds the amplitude verdict for both components. [Raw per-step histories, case, reference measurements and window verdict (gzip JSON)](assets/oss_matched_dx002_9s.json.gz)

## Interface work in the strong-coupling measurement window

For each accepted step, hold the final trial's pressure and viscous beam tractions fixed. Sum their work on the face displacement obtained by interpolating the accepted nodal displacement. Independently sum the work of the transposed force transfer at the nodes. These virtual works agree by the transpose identity. Also record traction work at the velocity prescribed to the fluid wall and the work of the relaxed nodal load actually applied to the structure. All terms use the structural load scale and are in J/m of depth. This diagnostic measures the interface transfer; a fluid energy balance also requires the volume and boundary terms.

At dx = 0.02 m, with Aitken coupling and three iterations allowed, steps 1801–1816 cover 1.87200–1.88864 s. The face and raw nodal works sum to −0.0124435 J/m with a largest single-step discrepancy of 4.34 × 10⁻¹⁹ J/m. The prescribed-wall work sums to −0.0153776 J/m. Load relaxation is unity, so the +0.0029341 J/m difference in applied versus wall work comes from their different motions. The 5–15 s measurement uses the same four quantities. Reproduce the early window using `run_similarity_corrected.py --dx .02 --solver aitken --max-iter 3 --t-end 1.88864 --t-measure-start 1.87199 --ckpt-every 100`. [Accepted-step work and numerical controls](assets/interface_work_dx002_16steps.json)

### Complete 15 s trajectory at 20 mm spacing

The Aitken run at fluid/solid density ratio 1 completed 14,423 steps. Of the 9,616 samples between 5.00032 and 14.99992 s, 8,320 satisfied the coupling tolerance under the three-iteration cap. The particle speed first exceeded the configured 5 m/s sound speed at 5.06584 s (5.028 m/s). The absolute axial tip displacement first exceeded the 0.35 m beam length at 5.24264 s, and the transverse displacement exceeded it at 8.86080 s. Peak particle speed over the run was 24.663 m/s.

Within the measurement window, autocorrelation gave a period of 0.21008 s against the case's expected band of 1.667–3.846 s. The second-half transverse amplitude was 4.726 times the first-half amplitude. These excursions and the lack of stationarity preclude a reference amplitude score. Across the 9,615 complete step intervals inside the window, the face and raw nodal works agree to within 7.68 × 10⁻¹³ J/m per step. Applied nodal work totals 473615.89 J/m and prescribed-wall work totals 81402.40 J/m. These are transfer diagnostics from an unstable trajectory.

Reproduce with `PYTHONPATH=src python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --solver aitken --max-iter 3 --t-end 15 --t-measure-start 5`. The archived run resumed at step 1800. Its history includes all tip samples and the complete measurement window for interface work. [Run controls and verdict](assets/similarity_corrected_dx002-aitken-body.json) · [Accepted-step histories](assets/similarity_corrected_dx002-aitken-body.npz)

### Admitted 9–24 s window at the SPHinXsys parameter point

At density ratio 10 and normalized stiffness 1400, the 24 s calculation reproduced all eight recorded channels of the earlier 9 s calculation through its last step. The longer run completed 23,077 steps. Its 14,424 measurement samples contain 13.44 measured cycles, with second/first transverse amplitude ratio 0.911. Peak particle speed during measurement is 0.723 m/s at a configured sound speed of 5 m/s. The published gate admits this window.

| Tip quantity | TensorSPH (mm) | Mean of three upstream records (mm) | Relative error |
|---|---:|---:|---:|
| Mean axial displacement | −17.821 | −17.658 | +0.92% |
| Axial half-range | 95.855 | 15.582 | +515.17% |
| Transverse half-range | 69.768 | 79.741 | −12.51% |

The comparison fails the pre-existing 15% requirement on axial half-range. Across the three consecutive five-second blocks the axial half-ranges are 54.99, 29.40 and 95.86 mm. At 20.0533 s the axial tip reaches −181.61 mm. In the last block its first percentile is −178.98 mm. The discrepancy extends over multiple samples. Run `PYTHONPATH=src python benchmarks/xval_fsi2/run_oss_matched.py --dx .02 --t-end 24 --warmup 9`. [Per-step histories, references and verdict](assets/oss_matched_dx002_24s.json.gz)

### Origin of the axial half-range in the matched 24 s trajectory

For an initially straight horizontal rod the tip displacement equals root translation plus change in total arc length plus the sum of segment horizontal projections minus segment lengths. Recording these quantities reproduced all eight original time series exactly. The largest discrepancy between the reconstructed and measured tip x displacement in the 9–24 s window was 9.37 × 10⁻¹⁷ m.

At the maximum retraction (20.05328 s) the fixed root contributed zero. The rod had lengthened by 13.597 mm, while segment rotations reduced its horizontal projection by 195.205 mm, giving a tip displacement of −181.608 mm. Four of the seventeen segments pointed upstream and the largest absolute segment strain was 7.97%. Large rotations therefore drive the axial half-range failure identified above. The upstream tip records alone do not resolve the corresponding upstream segment angles. [Five additional geometric histories and both extrema](assets/oss_axial_geometry_24s.json.gz)

### Aitken relaxation across output and restart boundaries

The former driver created a new Aitken accelerator at the start of each output chunk. Aitken carries its relaxation factor between physical steps even though it discards the previous residual at each step. Recreating it reset that factor. In two archived dx = 0.02 m runs with iteration cap three, tip displacement and peak speed first differed at step 101 when checkpoint intervals were 100 and 200 steps. Particle counts first differed at step 1589. The 100-step run also used an older restart later in its history.

The strong solver now retains the last relaxation factor on its state and writes it into the checkpoint. New checkpoints also record and validate the coupling tolerance and iteration cap. An older Aitken checkpoint starts from the initial factor when the field is absent. After the change, two fresh 220-step integrations with intervals of 100 and 200 produced bitwise-identical values in every archived channel. A separate regression restarts at step 13 with a different output cadence and checks every sample against a single uninterrupted 24-step chunk. [Cadence measurements and short-window controls](assets/aitken_iteration_caps_5p4s.json)

### Matched 200-step cadence with the former accelerator reset

Both runs started from the same initial state at dx = 0.02 m, with otherwise identical settings and no restart through 5.39968 s. In the 385 samples starting at 5.00032 s, increasing the maximum number of iterations from three to six reduced peak particle speed from 4.417 to 0.620 m/s and peak absolute axial displacement from 208.845 to 3.976 mm. Two steps missed the coupling tolerance at cap three and all steps met it at cap six. Neither run crossed the 5 m/s sound-speed threshold during these 5.4 s. The earlier 100-step-cadence run crossed it at 5.06584 s. [Three-iteration histories](assets/similarity_corrected_dx002-iter3-onset.npz)

Continuing the six-iteration trajectory to 15 s with the former checkpoint behavior gave a peak speed of 0.769 m/s in the 5–15 s window. Its transverse half-range was 41.343 mm and the second-half/first-half amplitude ratio was 1.062. Its autocorrelation period was 0.386 s against the expected 1.667–3.846 s band, so the amplitude score remains withheld. These records precede the cadence fix. [Full run and verdict](assets/similarity_corrected_dx002-iter6-15s.json) · [Accepted histories](assets/similarity_corrected_dx002-iter6-15s.npz)

### Three-iteration cap with continuous Aitken relaxation

Compare the former and corrected accelerators at the same 5,192 times, using the same physical inputs, three-iteration cap, relative tolerance 0.001 and 200-step output interval. The corrected job recovered its saved relaxation factor and particle state at step 800. Both histories contain the initial 800 samples. Tip displacement, peak speed and coupling residual first differ at step 201, the first step after the initial chunk. Particle counts first differ at step 1967.

| Quantity over 5.00032–5.39968 s (385 samples) | Former reset | Continuous relaxation |
|---|---:|---:|
| Peak particle speed (m/s) | 4.41681 | 0.55279 |
| Maximum absolute axial tip displacement (mm) | 208.845 | 1.354 |
| Maximum absolute transverse tip displacement (mm) | 133.035 | 13.434 |
| Steps outside the coupling tolerance | 2 | 0 |
| Largest relative coupling residual | 0.007261 | 0.000495 |

The corrected three-iteration run meets the inner coupling tolerance throughout the measured window. Estimating the benchmark oscillation period requires a longer trajectory. Reproduce with `PYTHONPATH=src python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --solver aitken --max-iter 3 --t-end 5.4 --t-measure-start 5 --ckpt-every 200 --ckpt /tmp/fsi2-cap3.pt --tag fixed-iter3-onset`. [Corrected run controls](assets/similarity_corrected_fixed-iter3-onset.json) · [Corrected histories](assets/similarity_corrected_fixed-iter3-onset.npz) · [Former histories](assets/similarity_corrected_dx002-iter3-onset.npz)

### Physical scale of the interface iteration residual

The strong-coupling history now records the Euclidean norm of the interface position residual divided by beam length, alongside the residual divided by its value at the first iteration of that step. The Aitken history also records the relaxation factor carried into the next step. The window summary converts the first norm back to metres. It omits a diagnostic when legacy samples in the measurement window lack that channel.

The three-iteration checkpoint at step 5192 was advanced another 50 steps. Every previously archived channel (21 in total) matched the independent continuation from the same checkpoint bit for bit over all 5242 samples. From 5.40072 to 5.45168 s every step converged in two iterations. The largest interface position residual norm was 3.2592 × 10⁻⁸ m and the largest relative residual was 7.7714 × 10⁻⁵. The carried relaxation factor ranged from 0.99999426 to 1. These are per-step coupling diagnostics. The benchmark tip-amplitude comparison uses the longer physical window. [Fifty measured steps, physical controls and matched channels](assets/aitken_interface_residual_50.json)

With continuous relaxation, the three- and six-iteration caps give distinct trajectories starting at step 2930. They retain identical particle counts over all 5192 samples. Both runs converge in two iterations on each of the 385 samples in 5.00032–5.39968 s. Increasing the cap changes peak speed from 0.55279 to 0.55964 m/s, maximum absolute axial tip displacement from 1.354 to 1.865 mm, and maximum absolute transverse displacement from 13.434 to 14.672 mm. In this window the histories reflect a difference established before 5 s. These values do not estimate a periodic tip amplitude. [Matched cap comparison and interface work](assets/continuous_aitken_caps_5p4s.json) · [Six-iteration histories](assets/similarity_corrected_fixed-iter6-onset.npz)

### Projecting accepted rod motion onto its dry bending modes

The six-iteration run with the former accelerator reset had a 0.386 s tip period. To distinguish first- and higher-mode motion, `--beam-modes` projects each accepted transverse nodal displacement onto the first two dry bending eigenvectors of the same discrete rod using its lumped mass matrix. It records each mode's signed contribution to the transverse tip displacement in metres. The residual tip displacement contains the remaining transverse modes of the linear basis. A complete-basis test recovers the tip displacement of an arbitrary nodal field.

At dx = 0.02 m the 18-node dry rod gives 0.37230 and 2.31991 Hz. The independent clamped-free Euler–Bernoulli values are 0.39473 and 2.47372 Hz. These dry frequencies alone cannot identify the mode of a coupled oscillation. On the continuous-relaxation, three-iteration trajectory at 5.45168 s, the measured transverse tip displacement is −6.3182 mm. The first mode contributes −10.3427 mm, the second +3.4242 mm and the remaining modes +0.6003 mm. All 23 previously recorded channels match a separate continuation across 5,242 samples. The 50 new modal samples characterize displacement at onset; they span too little time for a period estimate. [Discrete and analytic frequencies, matched channels and signed contributions](assets/transverse_mode_tip_50.json)

From 5.40072 to 6.39912 s, the first two modal tip contributions have RMS fluctuations of 4.674 and 2.655 mm over 961 samples. The remaining motion contributes 1.372 mm RMS. For each component, its covariance with total tip displacement divided by total tip variance gives its signed share of the variance. The shares sum to one by linearity, including when components cancel. In this interval the shares are 68.76%, 24.93% and 6.31% respectively. The second mode is present during onset; inferring a coupled oscillation period requires a longer sample. [Measured variance and controls](assets/transverse_mode_tip_first_second.json) · [All signed displacements](assets/transverse_mode_tip_first_second.npz)

Extending the same diagnostic through 8.49992 s yields 2,981 samples beginning at 5.40072 s. First-mode, second-mode and remaining-motion RMS fluctuations are 6.263, 3.030 and 1.510 mm. Their signed shares of total tip variance are 73.42%, 20.51% and 6.07%. All original observables agree sample for sample with the separate three-iteration continuation. The window covers only 3.10 s, shorter than three cycles throughout the admitted 1.667–3.846 s period band. [Window statistics and controls](assets/transverse_mode_tip_8p5s.json) · [Sampled modal contributions](assets/transverse_mode_tip_8p5s.npz)

With `--beam-modes`, the solver also projects the accepted transverse nodal load onto the mass-dual basis. Each modal work increment multiplies its generalized force by the corresponding accepted displacement increment. A complete-basis regression checks their sum against the direct transverse nodal work. In the three-iteration run from 8.50096 to 8.55192 s, the first mode, second mode and remaining transverse motion receive −2.150, −1.178 and −2.406 mJ/m. Axial work is −11.524 mJ/m. Across the 49 increments the largest difference from the independent total nodal work is 1.09 × 10⁻¹⁹ J/m. These signed values measure external work per unit depth over this interval. All 25 pre-existing channels match the separate continuation through step 8223. [Sampled work, comparison channels and window totals](assets/modal_load_work_50.json)

### Fifteen-second historical coupling control

At density ratio 1, normalized stiffness 5600 and a 1 s inlet ramp, the two three-iteration runs advanced 14423 steps. All 21 original channels match sample for sample with and without modal recording. Between 5.40072 and 14.99992 s the tip signal has a 0.208 s autocorrelation period and a second-half to first-half amplitude ratio of 1.725. Peak speed exceeds sound speed and both tip excursions exceed the rod length during this interval. The canonical amplitude score is withheld. First-mode, second-mode and remaining-motion signed variance shares are 96.47%, −0.31% and 3.84% over the full measurement window. These shares include the interval after the trajectory leaves the physical range. [Controls, gate and comparison channels](assets/legacy_cap3_15s_audit.json) · [Tip, modal and speed histories](assets/legacy_cap3_15s_audit.npz)

With continuous relaxation and the same density-ratio-one control, raising the iteration cap from three to six reduces unconverged steps from 1028 to 3 among the 9616 samples between 5.00032 and 14.99992 s. Peak particle speed drops from 27.699 to 0.907 m/s. The six-iteration transverse half range is 20.839 mm, its amplitude ratio is 0.857 and the autocorrelation period is 0.27664 s. The six-iteration control stays within the physical excursion limits but its period is outside the 1.667–3.846 s admission band and its materials differ from canonical FSI2. Both benchmark scores are withheld. [Matched 15 s results](assets/continuous_aitken_caps_15s.json) · [Sampled displacements, speed and iteration histories](assets/continuous_aitken_caps_15s.npz)

### Published inlet ramp through 25 s

At dx = 0.02 m and coupling cap six, the first beam-tip wall exit occurs
at 15.35560 s (tip height 0.410213 m, channel height 0.410 m). Across the
15–25 s measurement window the fluid inventory falls from 2136 to 682,
with a minimum of 499. Ten coupling steps fail the convergence criterion.
The peak particle speed reaches 11.71 m/s. These results withhold the
displacement and frequency scores against Turek–Hron FSI2.

In the quarter-second intervals directly before and after the exit, mean
whole-body drag changes from 8.15 to −41.36 N/m and mean lift from −124.81
to −138.13 N/m. Particle counts fall from 2129 to 2099 and then to 2072.
These are diagnostics of the failing run. Replay the wall, inventory,
load and stationarity checks from the archived full history:

```sh
p=docs/xval_fsi2/assets/canonical_dx002_25s
PYTHONPATH=src python benchmarks/xval_fsi2/audit_canonical_window.py "$p.json" "$p.npz"
```

The separate 1000-step matched outlet experiment from 13.104 s injects 216
particles in each branch. The default outlet removes 308 and the reflected
outlet removes 169. Peak speeds are 0.664 and 2.387 m/s respectively.
The 1.04 s comparison ends before the first wall exit. Its per-branch
diagnostics are in `assets/outlet_shared_state_1000.json`.

New weak- and strong-coupling histories record signed clearance from the
accepted beam's two boundary-particle rows to each channel wall. The gate
checks every recorded step, including startup. A negative clearance
withholds the score even when the tip centreline is inside. A restart
with missing historical clearance reports its number of observed steps
and withholds a clearance-based score. Older archives retain the tip
test. On the published-ramp trajectory at 13.104 s the minimum lower and
upper wall clearances were 0.187489 and 0.169469 m. At 24.99952 s they
were 0.131501 and 0.129484 m. These two snapshots cannot establish the
first intermediate surface crossing.

### Equilibrium at the start of the published ramp

At time zero the prescribed velocity, gravity and solid motion all vanish.
The continuum quiescent solution has zero acceleration. Evaluating the
actual strong-coupling fluid load before any time integration gives:

| Particle spacing (m) | Global acceleration RMS (m/s²) | Peak (m/s²) | Nearest boundary at the peak |
|---:|---:|---:|---|
| 0.02 | 7.144 | 132.436 | Beam, at (0.630, 0.190) m |
| 0.01 | 11.629 | 281.088 | Cylinder, at (0.195, 0.265) m |

The interior peak stays below 3e−11 m/s² at both spacings. The beam-region
RMS falls from 27.557 to 0.104 m/s² while the cylinder-region RMS rises
from below 2e−13 to 81.489 m/s². This localizes an initial body-boundary
defect before the inlet or beam has moved. Its contribution to the later
wall crossing requires a separate time-dependent control.

Run `PYTHONPATH=src python benchmarks/xval_fsi2/verify_startup_equilibrium.py`.
[Regional RMS and peak acceleration, counts and physical coordinates](assets/startup_equilibrium.json)

A frozen geometry control replaces the beam or cylinder wall samples used
by the fluid density and force sum with the originally excluded lattice
sites. Fluid positions, masses and velocities are identical. At 0.02 m
spacing, replacing the beam samples alone removes the startup peak; at
0.01 m the cylinder samples must be replaced. Replacing both reduces
the peak acceleration to 5.36e−12 and 2.24e−11 m/s², respectively. These
results isolate the wall quadrature error in the undeformed geometry.
A moving beam also needs a consistent deformed volume and surface traction.

A replay from 13.104 s retained both wall clearances through 15.45024 s.
Its times, tip displacements, peak fluid speeds and particle counts match
the archived canonical history exactly. The first observed upper-face
crossing in this interval is at 15.05296 s. The surface is 0.107 mm outside
and the tip centreline is at 0.400259 m. The tip centreline crosses the
0.410 m wall at 15.35560 s, 0.30264 s later. Face history before 13.104 s
was unavailable. [2256 accepted steps with both wall clearances](assets/beam_surface_onset_dx002.npz)

The weak and strong steppers now accept `lattice_cylinder_support=True`
(`--lattice-cylinder-support` in the similarity driver). The fluid RHS uses
the fixed lattice sites excluded by the rigid-cylinder mask. The body-load
estimator samples the physical circular surface with its original normals
and arc-length weights. Moving beam quadrature is unchanged.

At dx = 0.01 m, with both runs starting from rest and identical inlet and
coupling parameters, the maximum particle speed during the first 100 steps
(0.052 s) falls from 0.677122 to 0.000019373 m/s. All steps converge,
with zero injections and removals. At dx = 0.02 m the startup acceleration
is dominated by the beam, and changing the cylinder support leaves the
132.436 m/s² peak in place. The cylinder treatment is optional pending
the full-window velocity, body-load and structural comparison.
[Matched startup runs](assets/lattice_cylinder_100steps.json)

### Moving beam quadrature

With `--lattice-beam-support` the fluid force sum places one wall site at
each reference lattice location excluded by the beam buffer outside the
cylinder buffer. The centre of each section follows the two segment nodes
by linear interpolation. Its material offset rotates with the current
segment normal, and the site's velocity includes the time derivative of
that normal. Each site carries one reference lattice mass. Tests check
rigid motion, the velocity of a bending segment by central differences,
and quiescent weak and strong coupling at dx = 0.02 and 0.01 m. The
structural load still comes from the physical beam faces; the two
quadratures need separate dynamic work validation.

At dx = 0.02 m, the peak particle speed over the first 100 steps (0.104 s)
is 0.592125 m/s with surface particles, 0.00007795 m/s with moving beam
volume sites, and 0.00007752 m/s with both bodies using volume sites.
All branches retain 2559 particles and converge every coupling step.
Reproduce with the similarity driver using the published inlet ramp,
`--dx .02 --solver aitken --max-iter 6 --t-end .104 --t-measure-start .052`
and the desired volume options. [Matched initial trajectories](assets/lattice_beam_100steps.json)

The separate outlet comparison from 13.104 to 15.704 s covers 2500 steps.
Both branches inject 533 particles. The standard outlet removes 802, the
reflected outlet removes 295. Peak speeds are 3.819 and 2.387 m/s.
The standard tip crosses the upper wall at 15.3556 s. The reflected
branch shows no tip crossing in this interval. It ends with 238 more
particles than it started with. A full measurement window is needed to
establish the effect on body loads and tip motion.
[Matched 2500-step outlet comparison](assets/outlet_shared_state_2500.json)

A separate 200-step replay switches beam quadrature at 13.104 s from the
same deformed state. Both branches converge on every step and lose 19
particles. At 13.312 s the transverse tip displacements differ by 0.274 µm
and both peak particle speeds are 0.550845 m/s. Applied nodal work changes
from −0.92485 to −0.97238 mJ/m. The structural work is compared with the fluid-pair reaction below. [Common-state motion, work and particle balance](assets/beam_volume_shared_state_200.json)

### Full 25 s control with velocity from the coupling iterate

Starting from rest at dx = 0.02 m, the published inlet ramp, Aitken cap
six and `--iterate-wall-velocity` give a first **lower** tip-centreline
exit at 13.40768 s. The standard wall velocity first crossed the upper
wall at 15.35560 s. The iterate-based control therefore fails the physical
gate 1.94792 s earlier. During 15–25 s it injects 2050 and removes 3116
particles, ending with 769. Peak particle speed is 7.168 m/s and 11 steps
fail the coupling tolerance. Neither the amplitude nor the frequency is
admitted against the published reference. The complete time series and
both quarter-second load windows around the first exit are archived.

~~~sh
p=docs/xval_fsi2/assets/iterate_wall_dx002_25s
PYTHONPATH=src python benchmarks/xval_fsi2/audit_canonical_window.py "$p.json" "$p.npz"
~~~

[Full-interval verdict, loads and particle balance](assets/iterate_wall_dx002_25s.json) ·
[Complete accepted-step histories](assets/iterate_wall_dx002_25s.npz)

### Work of the fluid pair reactions

The strong driver accepts `--measure-beam-pair-work`. For each accepted
step it contracts the actual wall-site velocities with the fluid-on-wall
reactions from the final coupling evaluation, and multiplies by the step
duration. An isolated moving-wall test recovers the opposite fluid
momentum change dotted with the wall velocity for both quadratures.

From 13.104 to 13.312 s, surface quadrature produces **+0.55438 mJ/m** of
fluid-pair work on the beam; the applied structural work is **−0.92485
mJ/m**. With moving volume sites the sum of the reaction-force magnitudes
is zero at every sampled step, yet the structural estimator applies
**−0.97238 mJ/m**. The latter uses physical surface traction including
the configured impedance and friction terms. The default fluid wall
friction coefficient in this comparison is zero. The startup improvement
therefore leaves an unresolved interface load discrepancy in moving flow.
[Signed and absolute work and peak reaction magnitude](assets/beam_volume_shared_state_200.json)

### Fluid-side viscous wall traction

The FSI2 case now exposes the WCSPH fluid-wall viscosity blend in both
coupled solvers. `--fluid-wall-friction 1` applies full pair viscosity
against all solid walls; the default is zero. Checkpoints record the
choice. At the prescribed plane Couette profile (0.2 m gap, 0.2 m/s wall
speed and 0.2 Pa s dynamic viscosity), the analytic wall traction is
0.200000 Pa. Using the actual channel wall rows with the blend at one
gives only 0.028037 Pa. At dx = 0.02, 0.01 and 0.005 m the results agree
at the shown precision. Moving the wall sites to half-cell positions gives
0.099995 Pa; additionally prescribing the analytical linear continuation
of velocity in these ghost rows gives 0.199990 Pa. These last two cases
are frozen-profile controls. [Couette controls, sampled width, units and relative errors](assets/fluid_wall_couette.json)

On 200 matched steps from 13.104 s, activating the wall viscosity reduces
the stepwise absolute structural/pair work difference from 2.085 to
1.814 mJ/m. The signed fluid-pair and structural works still have opposite
signs (+0.250 and −0.906 mJ/m with the full blend). A change to this
coefficient alone falls short of a work-consistent coupling. Reproduce
with `verify_fluid_wall_shear.py` and `probe_wall_kinematics.py CHECKPOINT
--steps 200 --vary fluid_wall_friction` in `benchmarks/xval_fsi2`.
[Accepted-step work and particle balance](assets/fluid_wall_friction_shared_state_200.json)


### Channel shear reconstructed from fluid samples

With `--reconstruct-channel-shear --fluid-wall-friction 1`, the horizontal
channel ghosts extend the initial fluid lattice beyond each physical wall. Each ghost fits
a wall-normal tangential velocity slope to neighbouring wet-side samples
using SPH kernel weights and the prescribed velocity at the wall. Sites
with no wet support use the wall velocity. The fit regularizes normal
sample distances below 0.1 dx. The cylinder, beam and outlet keep their
existing velocity treatment.

For the Couette profile, the fitted reaction is 0.199990 Pa on all three
grids, with a relative error of −0.00513%. For a parabolic Poiseuille
profile in a frame translating at 0.3 m/s, the analytical bottom traction
is 0.8 Pa. At dx = 0.02, 0.01 and 0.005 m, the reactions are 0.74422,
0.77209 and 0.78602 Pa. Halving the spacing approximately halves the error.
These tests evaluate the fluid operator on exact profiles. Reproduce with
`verify_fluid_wall_shear.py` and `verify_fluid_wall_shear.py --poiseuille
--translation .3` in `benchmarks/xval_fsi2`.

[Couette reactions](assets/fluid_wall_couette.json) · [Poiseuille reactions](assets/fluid_wall_poiseuille.json)

With the initial half-cell implementation (commit `96ad88c`), a 200-step switch from the common 13.104 s checkpoint raises the maximum
fluid speed from 0.551 to 2.550 m/s and the stepwise absolute beam work
difference from 0.001814 to 1.2031 J/m. Both runs use full wall friction.
The stationary channel test isolates a geometry defect. At dx = 0.02 m
the upper fluid row lies on the 0.41 m wall, and introducing a half-cell
ghost there creates 14.78 kPa of pressure and −263.43 m/s² of vertical
acceleration at rest. At the commensurate spacings 0.0205 and 0.01 m,
the absolute vertical acceleration stays below 0.000003 m/s². The warm
switch changes the quadrature of an existing deformed state.
[Warm switch](assets/fitted_shear_shared_state_200.json) · [Stationary rows](assets/fitted_shear_channel_rest.json)

The corrected layout centres the nearest integer number of fluid rows
across the channel height, with ties rounded down. It preserves dx between
adjacent particles, including the ghosts. The inlet emits particles on
the same rows. On the 0.41 m channel with dx = 0.02 m, both outermost
fluid rows are 0.015 m from their physical planes. The top pressure at rest
falls to zero and the vertical acceleration magnitude is below 3e−14 m/s²
at both walls. This is a stationary-fluid check away from the body. The
fixed particle mass still assigns 20 rows a nominal transverse width of
0.40 m on this grid. Reproduce with `verify_channel_wall_rest.py`.
[Centred row geometry and stationary fluid measurements](assets/centred_shear_channel_rest.json)

Testing both walls at the actual channel height of 0.41 m also checks the
off-grid placement at dx = 0.02 m. With a prescribed 0.2 m/s Couette wall,
the analytical fluid-on-wall tractions are +0.097561 Pa on the bottom and
−0.097561 Pa on the top. The fitted operator recovers both to 0.0052% at
all four tested spacings. With a 0.2 m/s centreline Poiseuille profile the
traction is +0.390244 Pa at both walls. The fitted operator underpredicts
that value by 4.32% at dx = 0.02 m, 3.49% at 0.0205 m, 1.70% at 0.01 m,
and 0.855% at 0.005 m. The slightly coarser 0.0205 m lattice tiles the
height exactly and outperforms 0.02 m for the curved profile. These are
instantaneous reactions on prescribed fields. Reproduce with
`verify_channel_wall_rest.py --shear --dx .02 .0205 .01 .005`.
[Signed reactions and tributary widths](assets/centred_channel_wall_traction.json)

### Transient plane shear with stationary walls

A sinusoidal tangential velocity between stationary planes decays as
`u(y,t) = 0.2 sin(πy/H) exp(−νπ²t/H²)`. The periodic strip uses the
FSI2 channel height, viscosity, particle masses and WCSPH pair operator.
The tangential velocity evolves on fixed sites through explicit midpoint
steps. There is no streamwise variation or advection in this equation.
The endpoint is 8.51605 s, when the exact velocity has fallen to
exp(−0.1) of its initial value.

| dx (m) | Steps | Original velocity L2 error (%) | Fitted velocity L2 error (%) | Fitted bottom traction error (%) |
|---:|---:|---:|---:|---:|
| 0.0200 | 22 | 8.01488 | 0.03441 | −0.2821 |
| 0.0205 | 21 | 9.10507 | 0.03548 | −0.2125 |
| 0.0100 | 86 | 6.45011 | 0.00919 | −0.0531 |
| 0.0050 | 341 | 3.94631 | 0.00308 | −0.0163 |

Both layouts apply full wall viscosity. The fitted top-wall errors match
the bottom-wall errors at the shown precision. At dx = 0.01 m, changing
the diffusion step fraction from 0.2 to 0.1 gives 171 steps and leaves the
fitted velocity error at 0.00919%. This tests viscous evolution in an
undisturbed channel. The coupled rod and moving particle benchmarks
measure additional effects. Reproduce with `verify_channel_shear_decay.py`
and `verify_channel_shear_decay.py --dx .01 --step-fraction .1`.
[Endpoint velocities, analytic traction and both wall reactions](assets/channel_shear_decay.json)

### Returning the fluid pair reaction to the beam

The opt-in `--use-beam-pair-load` drives the rod with the pressure and
viscous forces actually exchanged by the WCSPH wall pairs. Both weak and
strong coupling accept this setting. Surface sites use the transpose of
the fluid wall velocity interpolation. For material volume sites, the
transpose also transfers the force couple generated by the offset from
the current segment centreline. A regression on a bent rod compares nodal
loads with the differentiated site positions, and independently checks
resultant, moment about the origin and virtual power. The body drag/lift
observers retain their surface-traction definitions.

With surface sites at 13.104 s, the 200-step sum of absolute differences
between applied rod work and fluid-pair work falls from 2.085 to
0.01568 mJ/m. The signed works change from −0.925 and +0.554 mJ/m to
+0.796 and +0.781 mJ/m. With moving beam and fixed cylinder volume
sites at 8.424 s, switching to the reaction reduces the absolute
difference from 30.514 to 2.181 mJ/m. All 200 steps converge in each
comparison. The two starting states belong to separate trajectories.

Reproduce using `probe_wall_kinematics.py CHECKPOINT --steps 200 --vary
use_beam_pair_load` at accepted steps 12600 and 8100, respectively. The
archives contain the initial settings, work, particle counts and iterations.
[Surface sites](assets/pair_load_surface_200.json) · [Volume sites](assets/pair_load_volume_200.json)

Starting from the same 8.424 s volume-site checkpoint and using pair loads
in both branches, supplying the fluid with the interface iterate displacement
divided by dt reduces the stepwise absolute work difference from 2.181 to
0.03693 mJ/m. Both branches converge in two iterations per step. The
largest instantaneous virtual-work transfer discrepancy is below 4e−19 J/m.
This short segment tests transfer consistency. The 25 s benchmark also
requires an admissible beam trajectory and a stationary measurement window.
Reproduce with `--vary iterate_wall_velocity --use-beam-pair-load`.
[Matched velocity trial](assets/pair_load_volume_iterate_200.json)

### Full 25 s window with cylinder and beam volume sites

With both body volume quadratures enabled and the original surface load
on the rod, all 24038 steps complete. The beam surface first passes the
bottom wall at 14.57664 s, followed by the tip centreline at 14.72328 s.
The 15–25 s interval meets the period and amplitude-stationarity tests,
but the body has already left the physical channel. The reference
drag/lift and tip-error verdict is withheld. Particle count decreases
from 2054 to 722 in this interval, exactly accounted for by 2050
injections and 3382 removals. Eleven of the 9615 recorded samples reach
the iteration cap without convergence.

Reproduce with `run_similarity_corrected.py --dx .02 --t-end 25
--t-measure-start 15 --solver aitken --max-iter 6 --beam-modes
--lattice-cylinder-support --lattice-beam-support` in `benchmarks/xval_fsi2`.
[Gate and window measurements](assets/volume_sites_dx002_25s.json) · [Complete sampled trajectory](assets/volume_sites_dx002_25s.npz)

### Torque from tangential forces on offset beam faces

With `--rotating-beam-faces`, the fluid receives the time derivative of
the two physical beam-face positions, including the change of face normal.
The rod receives the transpose of the same positional derivative for a
surface load. The weak and strong solvers share the two operators.
The moving volume-site load still uses its own material-site geometry.

Apply opposite tangential resultants of 1 N/m on the two faces of a
straight rod. With face separation h and angular velocity 2 rad/s,
the analytical moment per unit width is −h N and power is −2h W/m when h
is expressed in metres. The original centreline interpolation cancels
the couple. For h = 0.01, 0.02 and 0.04 m and rigid orientations 0 and
0.7 rad, the largest absolute moment error with rotating faces is
6.94e−18 N. A separate bent-rod regression compares the velocity with a
centred finite difference of the face locations and checks virtual work.

From the 13.104 s surface-site checkpoint, using the fluid pair reaction
in both 200-step runs, the stepwise absolute mismatch between applied
work and fluid-pair work increases from 0.01568 to 0.10263 mJ/m with the
rotating faces. All 200 steps converge in both runs. Spatial virtual work
agrees within 2.72e−20 J/m. This trial uses the step-start wall velocity;
the geometric correction alone does not improve this time-integrated metric.
The rotating-face treatment is opt-in.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/verify_beam_face_couple.py
python -m pytest -q tests/test_fsi2_similarity_corrected_run.py -k rotating_faces
python benchmarks/xval_fsi2/probe_wall_kinematics.py CHECKPOINT --steps 200 --vary rotating_beam_faces --use-beam-pair-load
```

[Analytical couple and power](assets/rotating_beam_face_couple.json) · [Matched transient work](assets/rotating_faces_shared_state_200.json)

### Full-window checks on the surface reaction and channel shear options

Two separate runs at dx = 0.02 m complete 24038 steps to 24.99952 s.
They address different changes relative to the canonical case. The
surface-reaction run uses the original horizontal channel layout, surface
sites and zero fluid-wall viscosity. It applies the actual WCSPH beam
reaction to the rod with the original centreline interpolation. The
centred-shear run uses full wall viscosity, centred channel rows and the
original structural traction estimator.

| Option | First beam-face exit | Samples failing coupling tolerance in 15–25 s | Tip autocorrelation period | Particle count at the final sample |
|---|---|---:|---:|---:|
| Pair-driven surface load | None over all 24038 samples | 0 | 7.020 s | 1317 |
| Centred channel shear | Top wall at 16.85944 s | 14 | 2.24328 s | 777 |

The canonical tip centreline exits at 15.35560 s. Applying the actual
surface reaction keeps the entire rod within the channel through this run.
Only one complete transverse upcrossing cycle occurs in the measurement
window. The autocorrelation period exceeds the admissible upper bound of
3.84615 s, and the reference-error verdict is withheld. The centred-shear
run passes the periodicity test but violates wall clearance. These results
retain the distinction between a verified local operator and a coupled
benchmark that passes its physical gates.

Run `benchmarks/xval_fsi2/run_similarity_corrected.py` with `--dx .02
--solver aitken --max-iter 6 --t-end 25 --t-measure-start 15 --beam-modes
--measure-beam-pair-work`, adding `--use-beam-pair-load` for the first
row or `--reconstruct-channel-shear --fluid-wall-friction 1` for the second.
[Pair-driven summary](assets/pair-driven-surface-dx002-25s.json) ·
[Pair-driven samples](assets/pair-driven-surface-dx002-25s.npz) ·
[Centred-shear summary](assets/centred-shear-dx002-25s.json) ·
[Centred-shear samples](assets/centred-shear-dx002-25s.npz)

### Full 25 s window with a zero-gradient outlet extension

At dx = 0.02 m, enabling the reflected outlet from startup keeps both
beam faces within the channel over all 24038 accepted steps. With the
original outlet the tip centreline exits at 15.35560 s. Over 15–25 s,
all 9615 coupling samples converge and the particle count changes from
2653 to 2647, with 2050 injections and 2056 removals between these samples.
The autocorrelation period of 3.08672 s falls within the specified band.
The transverse amplitude in the second half of the window is only 0.65593
times the first-half amplitude, failing stationarity. The full FSI2
reference comparison is withheld.

The independent inlet audit integrates the prescribed parabolic profile
and half-cosine ramp over the actual 24.99952 s. It predicts 1.639961 m²
of inlet area per unit depth. Row quadrature delivers 1.638942 m²,
of which 1.634400 m² was emitted in whole particles and 0.004542 m²
remains on the row clocks. The maximum per-row position discrepancy is
7.59e−15 m. Reconstructed injections (4086) and inferred removals
(3998) match the independently saved event arrays. The particle balance
closes exactly at every accepted step.

From the repository root, run

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 25 \
  --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --reflected-outlet \
  --ckpt reflected.pt --ckpt-every 200 --tag reflected-dx002-25s --out-dir results
python benchmarks/xval_fsi2/audit_particle_flux.py reflected.pt --through 24.999519999994344
```

[Window and reference verdict](assets/reflected-outlet-dx002-25s.json) ·
[All accepted samples](assets/reflected-outlet-dx002-25s.npz) ·
[Independent inlet audit](assets/reflected-outlet-inlet-clock.json)

### Effect of face rotation and trial wall velocity over the 25 s run

Starting from rest, return the actual fluid pair reaction to the rod.
Use the original open outlet and zero wall viscosity in each run.
The work column sums the absolute difference between applied nodal work
and pair work over 9614 increments in 15–25 s. The amplitude ratio
divides the transverse half-range in the second half of the window by
the half-range in its first half.

| Change to centreline interpolation and step-start wall velocity | Absolute work difference (mJ/m) | Autocorrelation period (s) | Amplitude ratio | Complete transverse upcrossing cycles |
|---|---:|---:|---:|---:|
| Original pair-driven run | 11.9412 | 7.02000 | 1.01947 | 1 |
| Rotating face offsets | 2.7131 | 2.12368 | 1.44875 | 3 |
| Trial wall velocity | 0.1944 | 7.02000 | 1.01947 | 1 |

All three rods stay in the channel for 24038 steps. Every coupling sample
in the measurement window converges. With rotating offsets the period
moves inside the 1.667–3.846 s band but the amplitude still grows.
With trial wall velocity, both tip components, total force components,
maximum particle speed and particle count reproduce the original
pair-driven histories exactly. The smaller work discrepancy alone does
not improve the physical period. Reference scoring is withheld in both
new runs.

Use the pair-driven command above, retaining `--use-beam-pair-load
--measure-beam-pair-work`, and add either `--rotating-beam-faces` or
`--iterate-wall-velocity` in separate runs. The NPZ arrays contain the
per-step pair and nodal work needed to reconstruct the last-window sums.

[Rotating faces](assets/rotating-pair-surface-dx002-25s.json) ·
[Rotating-face trajectory](assets/rotating-pair-surface-dx002-25s.npz) ·
[Trial wall velocity](assets/paired-iterate-surface-dx002-25s.json) ·
[Trial-velocity trajectory](assets/paired-iterate-surface-dx002-25s.npz)

### Reflected outlet at 25–35 s

Continue the reflected-outlet run at 0.02 m spacing from its 25 s checkpoint.
All 24038 previously accepted samples reproduce exactly in each saved array.
Over the full 33654 samples the beam stays in the channel. During 25–35 s,
all 9616 coupling samples converge. Particle count drops from 2646 to 2636,
with 2048 injections and 2058 removals between the two observations.

| Observation | 15–25 s | 25–35 s |
|---|---:|---:|
| Transverse half-range ratio (second half / first half) | 0.65593 | 0.89799 |
| Transverse autocorrelation period (s) | 3.08672 | 3.49336 |
| Window duration divided by autocorrelation period | 3.23922 | 2.86246 |
| Complete transverse upcrossing cycles | 2 | 3 |

The later interval satisfies the 0.8–1.25 amplitude ratio and the period
band. Its duration spans fewer than three autocorrelation periods, and
reference scoring remains withheld. The three complete midrange-level crossing
intervals give 0.38362 Hz, while the autocorrelation frequency is 0.28626 Hz.
Both estimators are archived. A 25–45 s observation window has been selected
for the next run with the original thresholds.

Use the 25 s command above and its saved checkpoint, keep the same physical
options, add `--resume` and set `--t-end 35 --t-measure-start 25`.
Use a new tag to retain the shorter output.
[Gate, frequencies and particle budget](assets/reflected-outlet-dx002-35s.json) ·
[All samples through 35 s](assets/reflected-outlet-dx002-35s.npz)

### Reflected-outlet amplitudes in the preselected 25–45 s window

Extend the same dx = 0.02 m run to 45 s, measuring from 25 s. The 33654
samples through 35 s are identical in every saved field to the previous
archive. Both beam faces remain in the channel at all 43269 accepted
steps. The 19231 measurements in the scoring window all satisfy the
coupling tolerance. There are 4098 injections and 4078 removals between
the first and last measurement, increasing particle count from 2646 to 2666.

The second-half to first-half transverse amplitude ratio is 1.01986 and
the autocorrelation period is 3.23960 s. The window spans 6.17335 such
periods. This window qualifies for comparison to the Turek–Hron FSI2
reference. Each amplitude is half the peak-to-peak tip displacement.

| Observable | Independent reference | Computed | Relative error |
|---|---:|---:|---:|
| Horizontal tip amplitude | 12.440 mm | 17.3974 mm | +39.850% |
| Transverse tip amplitude | 80.600 mm | 60.5274 mm | −24.904% |
| Horizontal upcrossing frequency | 0.760 Hz | 1.90226 Hz | +150.298% |
| Transverse upcrossing frequency | 0.400 Hz | 0.45712 Hz | +14.279% |

Both amplitudes miss the 15% target. The transverse frequency uses eight
complete upcrossing cycles and the horizontal frequency uses 36. They use
linear interpolation at each component's midrange level. Autocorrelation
gives different frequencies (2.35095 and 0.30868 Hz respectively). The
frequency comparison and the amplitude pass/fail decision are reported
separately. A matched 0.01 m run is in progress for spatial refinement.

Reproduce the 35 s continuation above, then use the same checkpoint with
`--resume --t-end 45 --t-measure-start 25` and a distinct output tag.
The NPZ arrays `tip_x` and `tip_y` restricted to `t >= 25` reproduce
both scored amplitudes and upcrossing frequencies.

[Complete window and reference errors](assets/reflected-outlet-dx002-45s.json) ·
[Full 45 s trajectory](assets/reflected-outlet-dx002-45s.npz)


### Reflected outlet with rotating beam faces and pair reaction

Start both runs from rest at 0.02 m spacing with identical material and
flow parameters, direct pair-reaction loads and rotating face offsets.
Switch only the outlet extension. Measure from the first accepted time
at or after 15 s through the last time step at 24.99952 s. The absolute
work mismatch sums the absolute difference between applied nodal work and
fluid pair work on each complete increment in this interval. Particle
inventory is checked at every step of the full run.

| Outlet | First → last particles in window | Injected | Removed | Absolute work mismatch (mJ/m) | Transverse half-range (mm) | Autocorrelation period (s) | Second/first half-range | Reference scoring |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Open | 2152 → 1309 | 2050 | 2893 | 2.7131 | 17.4249 | 2.1237 | 1.44875 | withheld |
| Reflected | 2627 → 2648 | 2050 | 2029 | 1483.8878 | 33.0594 | 5.3019 | 0.72122 | withheld |

Both histories have 24038 accepted samples with maximum
per-step count defect 0.
The minimum wall clearances across each complete history are
174.416 and 157.614 mm,
respectively. The numbers of unconverged samples in the window are
0 and 0.
The reference scoring column uses the original stationarity and period
criteria, including the minimum number of observed periods.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 25 --t-measure-start 15 \
  --solver aitken --max-iter 6 --beam-modes --use-beam-pair-load --rotating-beam-faces \
  --measure-beam-pair-work --reflected-outlet --tag reflected-rotating-pair-dx002 --out-dir results
python benchmarks/xval_fsi2/compare_rotating_outlets.py docs/xval_fsi2/assets
```

Omit `--reflected-outlet` and use a separate tag to repeat the open-outlet
control. [Matched windows and cumulative increments](assets/rotating-face-outlet-comparison.json) ·
[Reflected-outlet run report](assets/reflected-rotating-pair-dx002-25s.json) ·
[Complete trajectory](assets/reflected-rotating-pair-dx002-25s.npz) ·
[Open-outlet control](assets/rotating-pair-surface-dx002-25s.npz)

#### Trial wall velocity on the same reflected-outlet checkpoint

Save the reflected rotating-face run above with `--ckpt reflected-rotating.pt
--ckpt-every 200`. Restore its last accepted state at 24.99952 s twice
and advance each copy by 200 increments to 25.20752 s. Using the nodal
displacement iterate divided by the step size to set wall velocity reduces
the sum of absolute pair-versus-applied work differences from 31.0097 to
0.04252 mJ/m. Both copies inject 43 particles, remove 48 and end with 2643.
All 200 coupling steps converge. The final tip displacements of the two
runs are identical to the precision of the saved values. The test covers
0.208 s and gives no independent full-period amplitude measurement.

```sh
PYTHONPATH=src python benchmarks/xval_fsi2/probe_wall_kinematics.py reflected-rotating.pt \
  --steps 200 --vary iterate_wall_velocity --use-beam-pair-load
```

[Matched checkpoint, work and convergence results](assets/reflected-rotating-iterate-probe.json)


#### Rotating-face velocity and nodal force evaluation

The rotating-face option evaluates the directional derivative of the actual
two-sided face positions and its transpose with tensor operations. For a
normalized vector the derivative projects onto its perpendicular space
and divides by its length. The map uses this operation when normalizing
segments, node tangents and interpolated face normals. The transpose
passes the two face forces back through the same geometry, including
the thickness offset. Segment lengths below the existing floor use the
derivative of the floor-clamped normalization.

On 2, 18 and 36 nodes with 34 face sites, the maximum velocity difference
from forward autodiff is 2.220e-16 m/s.
The maximum nodal load difference from reverse autodiff is
4.441e-16 N/m. Rigid rotation
also has an independent exact face velocity. The 18-node median CPU times
for evaluating one velocity and one load are 0.362 ms with the
direct map and 2.331 ms with autodiff, on one CPU
thread over 15 alternating trials. These timings cover the two interface
operations. In the 200-step reflected-outlet checkpoint replay above,
both wall-velocity choices have identical particle inventories across
implementations. The largest terminal tip difference is
5.551e-17 m.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/xval_fsi2/verify_rotating_face_derivative.py
PYTHONPATH=src python -m pytest -q tests/test_rotating_face_derivatives.py tests/test_fsi2_similarity_corrected_run.py
```

[Geometry errors and CPU measurements](assets/rotating_face_derivative.json) ·
[Full checkpoint replay with the direct maps](assets/reflected-rotating-direct-probe.json)

### Published inlet ramp at two particle spacings

Repeat the open-outlet FSI2 baseline at 0.01 m spacing with the same benchmark material ratios, 10 s inlet ramp, mean speed 0.2 m/s, sound speed 5 m/s, Aitken coupling and cap of six iterations. The refined continuation used solver revision `9eb84a9e57b992bbea55c48dba85014794fc5a9a` and resumed the saved state at 7.072 s. Each accepted sample from rest to the requested 25 s is archived. Compare the first sample at or after 15 s through the last accepted time for each spacing. Counts of centreline exits span each **complete** trajectory. Particle inventory and coupling statistics refer to the **measurement window**. The [independent reference and similarity transformation](SIMILARITY_AND_REFERENCE_AUDIT.md) give a transverse reference frequency of 0.4 Hz at this velocity.

| Spacing (m) | Accepted samples | First tip exit (s) | Samples outside channel | Particles in window | Peak speed (m/s) | Unconverged steps | Tip y half-range (mm) | Reference scoring |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.020 | 24038 | 15.35560 | 2241 | 2136 → 682 | 11.711 | 10 | 383.799 | withheld |
| 0.010 | 48077 | none | 0 | 9283 → 6422 | 0.754 | 16 | 14.351 | withheld |

At 0.01 m no centreline sample leaves the channel. The tip oscillation half-range in the second half of the measurement window is 2.926 times the first half and no period is identified. Beam-surface clearance was measured for 34,477 of 48,077 samples after restart. Published displacement and frequency errors are therefore withheld.

The percentage inventory loss can be compared across grids using each grid's own starting particle count. The comparison file also records the reason for each scoring decision and the minimum and maximum tip heights in SI units.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .01 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --tag canonical-fine --out-dir results
python benchmarks/xval_fsi2/compare_canonical_spacing.py docs/xval_fsi2/assets
```

[Two-grid comparison](assets/canonical-spacing-comparison.json) · [Refined run audit](assets/canonical_dx001_25s.json) · [Refined time history](assets/canonical_dx001_25s.npz)

#### Independent inlet and outlet volume balance

Integrate the published parabolic velocity over the channel height and the accepted window. Independently reconstruct integer particle injection from the individual row velocities and the saved fractional row displacements. Each particle represents an area of dx² per unit depth. Difference the cumulative budgets at the first sample at or after 15 s and the terminal sample. The inferred outlet count follows from the observed channel inventory. At 0.01 m both reconstructed event counts match the two separately recorded event arrays. At 0.02 m that history recorded only total inventory.

| Spacing (m) | Injections | Removals | Emitted area (m²) | Continuum inlet (m²) | Removed area (m²) | Inventory change (m²) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.020 | 2050 | 3504 | 0.82000 | 0.81988 | 1.40160 | -0.58160 |
| 0.010 | 8199 | 11060 | 0.81990 | 0.81997 | 1.10600 | -0.28610 |

On both grids inlet delivery is close to the continuum integral while outlet particle removal exceeds delivery over the window. Run the two trajectories above with separate checkpoint paths (`--ckpt` and `--ckpt-every 200`), then reproduce the comparison.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python benchmarks/xval_fsi2/compare_canonical_flux.py coarse.pt fine.pt
PYTHONPATH=src OMP_NUM_THREADS=1 python benchmarks/xval_fsi2/compare_canonical_flux.py --archive docs/xval_fsi2/assets
```

[Independent row clocks, analytic fluxes, outlet counts and signed inventory changes](assets/canonical-spacing-inlet-flux.json)

### Trial wall velocity through the full 25 s rotating-face run

Repeat the reflected-outlet, rotating-face, pair-reaction case from rest with the coupling iterate displacement divided by the time step as the wall velocity. Particle spacing is 0.02 m, mean inlet speed is 0.2 m/s, and the wall-friction blend is zero in both runs. The time grids match at all 24,038 accepted samples. In 15–25 s sum |applied nodal work − fluid pair work| over complete increments. The absolute value is taken before summation to avoid cancellation.

| Wall velocity | Work mismatch (J/m) | Tip transverse half-range (mm) | Period (s) | Converged window samples | Final particle count |
|---|---:|---:|---:|---:|---:|
| Step-start velocity | 1.483888 | 33.0594 | 5.30192 | 9615 | 2648 |
| Coupling iterate velocity | 0.007371 | 33.0594 | 5.30192 | 9615 | 2648 |

The work mismatch decreases by a factor of 201.3. The recorded tip displacements, drag, lift, peak particle speed and applied nodal work are identical sample by sample. The fluid pair work uses the supplied wall velocity. The period lies outside the independently specified 1.667–3.846 s band and the half-range ratio is 0.7212, so published amplitude and frequency errors remain unscored.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/run_similarity_corrected.py --dx .02 --t-end 25 --t-measure-start 15 --solver aitken --max-iter 6 --beam-modes --use-beam-pair-load --rotating-beam-faces --measure-beam-pair-work --reflected-outlet --iterate-wall-velocity --tag reflected-rotating-iterate-dx002 --out-dir results
python benchmarks/xval_fsi2/compare_rotating_outlets.py docs/xval_fsi2/assets --compare-wall-velocity
```

[Ten cumulative windows per run](assets/reflected-rotating-wall-work.json) · [Full iterate-velocity trajectory](assets/reflected-rotating-iterate-dx002-25s.npz) · [Run report](assets/reflected-rotating-iterate-dx002-25s.json)

### Viscous wall kinematics on the common rotating-face state

Restore the identical accepted state at 24.99952 s for four trials. Keep the reflected outlet, rotating faces, direct pair load and Aitken controls. Select either the saved zero fluid-wall viscosity blend or the full pair-viscosity blend, and independently select the velocity used at the moving wall. In each trial advance 200 steps (0.208 s). The viscosity is switched at restart, so the full-viscosity observations are transient.

| Fluid-wall blend | Wall velocity | Sum of absolute work discrepancies (mJ/m) | Terminal tip y displacement (mm) |
|---:|---|---:|---:|
| 0 | Step start | 31.00972 | −7.874343 |
| 0 | Iterate | 0.04252 | −7.874343 |
| 1 | Step start | 30.16733 | −7.577338 |
| 1 | Iterate | 0.03014 | −7.578292 |

With the full viscosity blend, the terminal transverse displacement changes by 0.954 micrometres when switching wall velocity. All four trials end with 2643 particles, and every interface step meets the coupling tolerance. The independently accumulated applied nodal and fluid-pair works test local work consistency over the common interval. A benchmark oscillation period requires a longer record.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmarks/xval_fsi2/probe_wall_kinematics.py reflected-rotating.pt --steps 200 --use-beam-pair-load --wall-friction 1
```

[Full-viscosity matched trials](assets/reflected-rotating-viscous-iterate-probe.json) · [Zero-viscosity matched control](assets/reflected-rotating-iterate-probe.json)
