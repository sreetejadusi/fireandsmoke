import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 🛠️ SETUP & DATA LOADING
# ==========================================
csv_path = "plots/advanced_fire_analysis.csv"
if not os.path.exists(csv_path):
    print(f"Error: Could not find {csv_path}. Make sure the file exists.")
    exit(1)

df = pd.read_csv(csv_path)

# Filter out empty frames
df_clean = df[df["ID"] != "None"].copy()

cols_to_numeric = ["YOLO_Conf", "Flicker_Score", "Growth_Score", "FINAL_SCORE", "Streak"]
for col in cols_to_numeric:
    df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

# For temporal tracking over time, aggregate per frame (taking the primary/maximum scoring fire object)
df_frame = df_clean.groupby("Frame").agg({
    "YOLO_Conf": "max",
    "Flicker_Score": "max",
    "Growth_Score": "max",
    "FINAL_SCORE": "max",
    "Streak": "max",
    "Alarm": lambda x: "YES" if "YES" in x.values else "NO"
}).reset_index()

# Sort by frame
df_frame = df_frame.sort_values("Frame").reset_index(drop=True)

# Apply gentle rolling mean (window=5 sampled frames = 0.5s) to smooth frame-to-frame noise
WINDOW_SIZE = 5
df_smooth = df_frame.copy()
numeric_cols = ["YOLO_Conf", "Flicker_Score", "Growth_Score", "FINAL_SCORE"]
df_smooth[numeric_cols] = df_frame[numeric_cols].rolling(window=WINDOW_SIZE, min_periods=1).mean()

# Set Academic Style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("paper", font_scale=1.4)

# ==========================================
# 📊 CHART 1: The Clean Temporal Analysis
# ==========================================
plt.figure(figsize=(12, 6))

plt.plot(
    df_smooth["Frame"],
    df_smooth["YOLO_Conf"],
    label="Visual Confidence (YOLO)",
    color="#1f77b4",
    linewidth=2,
    linestyle="--",
    alpha=0.75,
)
plt.plot(
    df_smooth["Frame"],
    df_smooth["Flicker_Score"],
    label="Flicker Cue (Ft)",
    color="#ff7f0e",
    linewidth=2,
    linestyle="-.",
    alpha=0.75,
)
plt.plot(
    df_smooth["Frame"],
    df_smooth["Growth_Score"],
    label="Growth Cue (Gt)",
    color="#2ca02c",
    linewidth=2,
    linestyle=":",
    alpha=0.75,
)
plt.plot(
    df_smooth["Frame"],
    df_smooth["FINAL_SCORE"],
    label="Fused Safety Score (St)",
    color="#d62728",
    linewidth=2.8,
)

plt.axhline(
    y=0.65, color="black", linestyle="--", linewidth=1.8, label="Alarm Threshold (0.65)"
)

plt.title(
    "Fig 1: Temporal Evolution of Fire Features (Smoothed)",
    fontsize=16,
    fontweight="bold",
)
plt.xlabel("Frame Number")
plt.ylabel("Normalized Score [0, 1]")
plt.legend(loc="upper right", frameon=True)
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig("plots/Fig1_Temporal_Analysis_Clean.png", dpi=300)
plt.close()
print("✅ Generated Fig 1 (Clean Temporal Analysis)")

# ==========================================
# 📊 CHART 2: Stacked Area (Feature Contribution)
# ==========================================
# Reflects exact Eq (9) weights: wc=0.6, wf=0.2, wg=0.2
plt.figure(figsize=(12, 6))

y1 = df_smooth["YOLO_Conf"] * 0.6
y2 = df_smooth["Flicker_Score"] * 0.2
y3 = df_smooth["Growth_Score"] * 0.2

plt.stackplot(
    df_smooth["Frame"],
    y1,
    y2,
    y3,
    labels=[
        "YOLO Confidence Contribution (60%)",
        "Flicker Variance Contribution (20%)",
        "Spatial Growth Contribution (20%)",
    ],
    colors=["#a6cee3", "#fdbf6f", "#b2df8a"],
    alpha=0.85,
)

plt.plot(
    df_smooth["Frame"],
    df_smooth["FINAL_SCORE"],
    color="black",
    linestyle="-",
    linewidth=2,
    label="Total Fused Score (St)",
)
plt.axhline(y=0.65, color="red", linestyle="--", linewidth=2, label="Alarm Threshold (0.65)")

plt.title(
    "Fig 2: Contribution of Features to Final Safety Score",
    fontsize=16,
    fontweight="bold",
)
plt.xlabel("Frame Number")
plt.ylabel("Weighted Score Contribution")
plt.legend(loc="upper left", frameon=True)
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig("plots/Fig2_Feature_Contribution.png", dpi=300)
plt.close()
print("✅ Generated Fig 2 (Stacked Area Contribution)")

# ==========================================
# 📊 CHART 3: Alarm Response Timeline
# ==========================================
plt.figure(figsize=(12, 5))

df_frame["Alarm_Binary"] = df_frame["Alarm"].apply(lambda x: 1 if x == "YES" else 0)

ax1 = plt.gca()
ax1.plot(
    df_frame["Frame"],
    df_frame["FINAL_SCORE"],
    color="#333333",
    label="Fused Safety Score (St)",
    linewidth=1.5,
)
ax1.axhline(y=0.65, color="gray", linestyle="--", alpha=0.7, label="Threshold (0.65)")
ax1.set_ylabel("Safety Score")
ax1.set_ylim(0, 1.1)

# Highlight active alarm events (consecutive streak >= 3 with cooldown)
alarm_frames = df_frame[df_frame["Alarm_Binary"] == 1]["Frame"].values
for af in alarm_frames:
    # Shade cooldown window around alarm trigger (approx 100 frames = 10s at 10fps sampled)
    ax1.axvspan(af, af + 15, color="#ff9999", alpha=0.6, label="Alarm Trigger Event" if af == alarm_frames[0] else "")

plt.title(
    "Fig 3: System Response & Alarm Activation Regions (k=3 Confirmation & Cooldown)",
    fontsize=16,
    fontweight="bold",
)
plt.xlabel("Frame Number")
plt.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig("plots/Fig3_Alarm_Response.png", dpi=300)
plt.close()
print("✅ Generated Fig 3 (Alarm Response Timeline)")

# ==========================================
# 📊 CHART 4: Feature Distribution (Violin Plot)
# ==========================================
plt.figure(figsize=(10, 6))

df_melt = df_frame.melt(
    id_vars=["Frame"],
    value_vars=["YOLO_Conf", "Flicker_Score", "Growth_Score", "FINAL_SCORE"],
    var_name="Feature",
    value_name="Score",
)

sns.violinplot(
    x="Feature",
    y="Score",
    hue="Feature",
    data=df_melt,
    palette="muted",
    inner="quartile",
    legend=False
)
plt.title(
    "Fig 4: Statistical Distribution of Feature Scores", fontsize=16, fontweight="bold"
)
plt.ylabel("Score Density")
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig("plots/Fig4_Feature_Distribution.png", dpi=300)
plt.close()
print("✅ Generated Fig 4 (Violin Distribution Plot)")

print("\n🎉 All 4 publication figures successfully generated and saved to plots/")
