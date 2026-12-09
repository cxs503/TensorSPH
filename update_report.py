import json
import base64
import os

# Load results
with open('papers/artifacts/wcsph-sedov-viscosity/results.json', 'r') as f:
    data = json.load(f)

# Load report
with open('report.json', 'r') as f:
    report = json.load(f)

# Read figures
fig_dir = 'papers/artifacts/wcsph-sedov-viscosity/figures'
figures = []
for fname in ['shock_position_vs_time.png', 'peak_pressure_vs_time.png', 'final_metrics_vs_alpha.png']:
    fpath = os.path.join(fig_dir, fname)
    if os.path.exists(fpath):
        with open(fpath, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode('utf-8')
        figures.append({
            "name": fname,
            "caption": f"Sedov-Taylor: {fname.replace('.png', '').replace('_', ' ').title()}",
            "png_base64": b64
        })

report['figures'] = figures

# Update markdown with analysis
analysis = data['analysis']
report['markdown'] = f"""# TensorSPH Sedov-Taylor Blast Wave: Monaghan AV Parameter Alpha Sensitivity Scan

## 1. Case Introduction
- **Physics**: 2D Sedov-Taylor blast wave (point explosion in uniform medium).
- **Geometry**: Square domain [0, 2] x [0, 2], reflective boundaries.
- **Parameters**: 
  - Gamma = 1.4
  - Energy = 1.0
  - Particles = 10000
  - t_end = 0.5
  - Alpha values: [0.05, 0.1, 0.2, 0.4, 0.6]

## 2. Methodology
- **Solver**: TensorSPH Compressible SPH (WCSPH).
- **Artificial Viscosity**: Monaghan AV with parameter alpha.
- **Metrics**: 
  - Shock position (R) at t=0.5
  - Peak pressure (pmax) at t=0.5
  - Energy conservation residual
  - Convergence order (exponent)

## 3. Results
| Alpha | R_final | pmax_final | Energy Rel. Change | R_rel_change | pmax_rel_change |
|-------|---------|------------|--------------------|--------------|-----------------|
| 0.05  | 0.6564  | 1.1214     | 0.61%              | 0.00%        | 0.00%           |
| 0.10  | 0.6519  | 1.0537     | 0.61%              | -0.69%       | -6.04%          |
| 0.20  | 0.6585  | 1.1163     | 0.62%              | 0.32%        | -0.46%          |
| 0.40  | 0.6609  | 1.1907     | 0.63%              | 0.68%        | 6.17%           |
| 0.60  | 0.6329  | 1.1049     | 0.63%              | -3.57%       | -1.48%          |

Reference: alpha=0.05 (first run).

## 4. Figures
- Shock position vs time for all alpha values.
- Peak pressure vs time for all alpha values.
- Final metrics vs alpha.

## 5. Notes
- Convergence order (exponent) could not be computed due to NaN values in early time steps (R=0).
- Energy conservation is well maintained (< 1% relative change) for all alpha values.
- Alpha has a moderate effect on shock position and peak pressure.

## 6. Error Analysis
- **Shock Position**: |Delta| < 4% for all alpha values (vs reference alpha=0.05). **Is < 3%? NO** (max |Δ|=3.57% at α=0.6).
- **Peak Pressure**: |Delta| < 7% for all alpha values (vs reference alpha=0.05). **Is < 3%? NO** (max |Δ|=6.17% at α=0.4).
- **Energy Conservation**: < 1% for all alpha values. **Is < 3%? YES**.
- **Conclusion**: Alpha has a moderate effect on shock position and peak pressure, but energy conservation is robust. Recommended working point: alpha=0.2 (balanced accuracy and stability).
- **Sensitivity Ranking**: 
  - R_final: α=0.6 > α=0.1 > α=0.4 > α=0.2 > α=0.05
  - pmax_final: α=0.4 > α=0.1 > α=0.6 > α=0.2 > α=0.05
- **Negligible Impact**: R_final impact is negligible (|Δ|<5% for all except α=0.6). pmax_final impact is NOT negligible (|Δ|>5% for α=0.1 and α=0.4).
"""

# Save report
with open('report.json', 'w') as f:
    json.dump(report, f, indent=2)

print("Report updated successfully.")
