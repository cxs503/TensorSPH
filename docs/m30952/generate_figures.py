import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# Load results
with open('papers/artifacts/wcsph-sedov-viscosity/results.json', 'r') as f:
    data = json.load(f)

alpha_values = data['alpha_values']
results = data['results']

# Create figures directory
fig_dir = 'papers/artifacts/wcsph-sedov-viscosity/figures'
os.makedirs(fig_dir, exist_ok=True)

# Figure 1: Shock position vs time
plt.figure(figsize=(10, 6))
for res in results:
    alpha = res['alpha']
    series = res['series']
    t = [s['t'] for s in series]
    R = [s['R'] for s in series]
    plt.plot(t, R, label=f'α={alpha}', marker='o', markersize=4)
plt.xlabel('Time')
plt.ylabel('Shock Position R')
plt.title('Sedov-Taylor: Shock Position vs Time for Different α')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'shock_position_vs_time.png'))
plt.close()

# Figure 2: Peak pressure vs time
plt.figure(figsize=(10, 6))
for res in results:
    alpha = res['alpha']
    series = res['series']
    t = [s['t'] for s in series]
    pmax = [s['pmax'] for s in series]
    plt.plot(t, pmax, label=f'α={alpha}', marker='s', markersize=4)
plt.xlabel('Time')
plt.ylabel('Peak Pressure pmax')
plt.title('Sedov-Taylor: Peak Pressure vs Time for Different α')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'peak_pressure_vs_time.png'))
plt.close()

# Figure 3: Final metrics vs alpha
plt.figure(figsize=(10, 6))
R_finals = [res['R_final'] for res in results]
pmax_finals = [res['pmax_final'] for res in results]
energy_finals = [res['energy_rel_change'] for res in results]

x = range(len(alpha_values))
plt.plot(x, R_finals, 'o-', label='R_final', color='blue')
plt.plot(x, pmax_finals, 's-', label='pmax_final', color='red')
plt.plot(x, energy_finals, '^-', label='Energy Rel. Change', color='green')
plt.xticks(x, [str(a) for a in alpha_values])
plt.xlabel('Alpha (α)')
plt.ylabel('Value')
plt.title('Sedov-Taylor: Final Metrics vs α')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'final_metrics_vs_alpha.png'))
plt.close()

print("Figures generated successfully.")
