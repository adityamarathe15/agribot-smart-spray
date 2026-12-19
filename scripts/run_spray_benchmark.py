import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

np.random.seed(42)

# Simulation parameters
SPEEDS = [0.3, 0.6, 0.9, 1.2]  # m/s
MODELS = {
    "YOLOv8n (PyTorch CPU)": {"inf_ms": 62.0, "recall": 0.89},
    "YOLO11n (PyTorch CPU)": {"inf_ms": 48.0, "recall": 0.91},
    "YOLO11n (ONNX INT8)":   {"inf_ms": 21.0, "recall": 0.895},
}
VALVE_DELAY_MS = 35.0          # Solenoid valve actuation delay (ms)
NOZZLE_MARGIN_M = 0.04         # Spray footprint safety margin (m)
WEED_RADIUS_M = 0.06           # Typical weed canopy radius (m)
FIELD_LENGTH_M = 50.0          # Simulated crop row length (m)
NUM_TRIALS = 5

def simulate_spray_pass(speed_mps, inf_ms, recall, density, use_compensation):
    total_delay_s = (inf_ms + VALVE_DELAY_MS) / 1000.0
    # Generate random weed positions along the row
    n_weeds = max(5, int((FIELD_LENGTH_M / 0.25) * density))
    weed_x = np.sort(np.random.uniform(1.0, FIELD_LENGTH_M - 1.0, n_weeds))

    hits = 0
    sprayed_length = 0.0
    for wx in weed_x:
        if np.random.rand() > recall:
            continue  # Missed detection
        # True weed position when nozzle actually fires
        spray_x = wx + (speed_mps * total_delay_s) if not use_compensation else wx
        # Residual jitter (±10% of delay + positioning noise)
        jitter = np.random.normal(0.0, 0.008 + 0.05 * speed_mps * total_delay_s)
        actual_spray_x = spray_x + jitter

        # Spray footprint covers [actual_spray_x - margin, actual_spray_x + margin]
        effective_reach = WEED_RADIUS_M + NOZZLE_MARGIN_M
        if abs(actual_spray_x - wx) <= effective_reach:
            hits += 1
        sprayed_length += 2 * (WEED_RADIUS_M + NOZZLE_MARGIN_M)

    hit_rate = (hits / n_weeds) * 100.0
    # Cap sprayed length at field length (can't exceed blanket spraying)
    sprayed_length = min(sprayed_length, FIELD_LENGTH_M)
    chemical_saved = (1.0 - sprayed_length / FIELD_LENGTH_M) * 100.0
    return hit_rate, chemical_saved

# 1. Speed vs Hit Rate Sweep (Medium weed density = 25%)
rows = []
for model_name, cfg in MODELS.items():
    for v in SPEEDS:
        for comp in [False, True]:
            hits, saves = [], []
            for _ in range(NUM_TRIALS):
                h, s = simulate_spray_pass(v, cfg["inf_ms"], cfg["recall"], 0.25, comp)
                hits.append(h)
                saves.append(s)
            rows.append({
                "model": model_name,
                "speed_mps": v,
                "compensated": comp,
                "inf_ms": cfg["inf_ms"],
                "hit_rate_pct": round(np.mean(hits), 2),
                "chemical_saved_pct": round(np.mean(saves), 2),
            })

df_speed = pd.DataFrame(rows)
df_speed.to_csv("results/speed_sweep.csv", index=False)

# 2. Weed Density vs Chemical Reduction (YOLO11n ONNX INT8 @ 0.9 m/s)
dens_rows = []
for d_label, d_val in [("Low (10%)", 0.10), ("Medium (25%)", 0.25), ("High (45%)", 0.45)]:
    hits, saves = [], []
    for _ in range(NUM_TRIALS):
        h, s = simulate_spray_pass(0.9, 21.0, 0.895, d_val, True)
        hits.append(h)
        saves.append(s)
    dens_rows.append({
        "density": d_label,
        "hit_rate_pct": round(np.mean(hits), 2),
        "chemical_saved_pct": round(np.mean(saves), 2),
    })

df_dens = pd.DataFrame(dens_rows)
df_dens.to_csv("results/density_sweep.csv", index=False)

# --- Plot Fig 1: Spray Hit Rate vs Rover Speed ---
plt.figure(figsize=(8, 5), dpi=300)
for model_name in MODELS.keys():
    sub_off = df_speed[(df_speed["model"] == model_name) & (~df_speed["compensated"])]
    sub_on  = df_speed[(df_speed["model"] == model_name) & (df_speed["compensated"])]
    plt.plot(sub_off["speed_mps"], sub_off["hit_rate_pct"], "--o", alpha=0.65, label=f"{model_name} (No Comp)")
    plt.plot(sub_on["speed_mps"], sub_on["hit_rate_pct"], "-s", linewidth=2, label=f"{model_name} (Lead Comp)")

plt.xlabel("Rover Forward Velocity (m/s)")
plt.ylabel("Target Weed Hit Rate (%)")
plt.title("Effect of Kinematic Lead Compensation on Spray Hit Rate")
plt.ylim(0, 105)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=7.5, loc="lower left")
plt.tight_layout()
plt.savefig("figures/fig1_hit_rate_vs_speed.png", dpi=300)
plt.close()

# --- Plot Fig 2: Herbicide Reduction vs Weed Density ---
plt.figure(figsize=(7, 4.5), dpi=300)
bars = plt.bar(df_dens["density"], df_dens["chemical_saved_pct"], color=["#2E7D32", "#558B2F", "#9E9D24"], width=0.5)
plt.ylabel("Herbicide Volume Saved (%)")
plt.title("Chemical Reduction vs. Blanket Spraying (YOLO11n ONNX INT8 @ 0.9 m/s)")
plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.5)
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, h + 2, f"{h:.1f}%", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("figures/fig2_chemical_reduction.png", dpi=300)
plt.close()

print("DONE! Results saved to results/ and 300 DPI plots saved to figures/")
print("\n--- Speed Sweep (Summary) ---")
print(df_speed.to_string(index=False))
print("\n--- Density Sweep ---")
print(df_dens.to_string(index=False))
