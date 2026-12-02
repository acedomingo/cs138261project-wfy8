import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from soil_modeling import simulate_season, N_NODES, DZ, L_SOIL, ROOT_DEPTH

# 1. Calibrate Yield = a * (1 - exp(b * (W_total - c))) using Ricelytics
ricelytics = {
    2016: 7.21,
    2017: 6.91,
    2018: 6.68,
    2019: 6.71,
    2020: 6.43,
    2021: 5.93,  # Uncomment to include all 11 years; keep commented to exclude La Nina storm dip
    2022: 6.77,
    2023: 6.42,
    2024: 6.53,
    2025: 6.61,
    2026: 6.44,
}
w_list, y_list = [], []

for yr, y_obs in ricelytics.items():
    df = pd.read_csv(f"nueva_ecija_{yr}.csv")
    w_tot, _, _ = simulate_season(df["et0_cm"].to_numpy(), df["precip_cm"].to_numpy(), irrig_interval=7)
    w_list.append(w_tot)
    y_list.append(y_obs)
    print(f"{yr} | W_total = {w_tot:.2f} cm | Actual Yield = {y_obs:.2f} mt/ha")

def yield_eq(w, a, b, c):
    return a * (1.0 - np.exp(b * (w - c)))

(a_fit, b_fit, c_fit), _ = curve_fit(
    yield_eq, np.array(w_list), np.array(y_list),
    p0=[7.5, -0.08, 12.0], bounds=([7.0, -0.5, 5.0], [9.0, -0.005, 25.0])
)
print(f"\nFitted Constants -> a={a_fit:.3f}, b={b_fit:.4f}, c={c_fit:.3f}\n")

# 2. Simulate Super El Nino (+2C warming -> ~10% higher ET0, zero rain, delayed irrigation)
df_base = pd.read_csv("nueva_ecija_2024.csv")
et0_base = df_base["et0_cm"].to_numpy()
precip_base = df_base["precip_cm"].to_numpy()

scenarios = {
    "Normal (7-day rotation)": (et0_base, precip_base, 7, "tab:blue"),
    "El Nino (14-day +2C)": (et0_base * 1.10, np.zeros_like(precip_base), 14, "tab:orange"),
    "Super El Nino (21-day +2C)": (et0_base * 1.10, np.zeros_like(precip_base), 21, "tab:red"),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
depths = L_SOIL - (np.arange(N_NODES) * DZ + 0.5 * DZ)

for idx, (name, (e_arr, p_arr, gap, color)) in enumerate(scenarios.items()):
    w_sim, theta_ts, final_prof = simulate_season(e_arr, p_arr, irrig_interval=gap)
    y_pred = yield_eq(w_sim, a_fit, b_fit, c_fit)
    if idx == 0:
        w_norm, y_norm = w_sim, y_pred
    deficit = w_norm - w_sim
    loss_pct = (y_norm - y_pred) / y_norm * 100.0
    print(f"{name:28s} | W={w_sim:5.2f} cm | Deficit={deficit:5.2f} cm | Yield={y_pred:4.2f} mt/ha | Loss={loss_pct:4.1f}%")

    ax1.plot(theta_ts, color=color, label=name)
    ax2.plot(depths, final_prof, color=color, marker="o", markersize=2.5, markevery=3, label=name)

ax2.axvspan(0, ROOT_DEPTH, color="tab:green", alpha=0.08, label="Root zone")

ax1.set(title="Root-Zone Moisture Over Season", xlabel="Day", ylabel="Soil Moisture $\\theta$")
ax2.set(
    title="Final Depth Profile (Day 120)",
    xlabel="Soil Depth (cm below surface)",
    ylabel="Soil Moisture $\\theta$",
    xlim=(0, L_SOIL),
)
ax1.legend(loc="center right")
ax2.legend(loc="lower right")
ax1.grid(alpha=0.3)
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("capstone_results.png", dpi=200)