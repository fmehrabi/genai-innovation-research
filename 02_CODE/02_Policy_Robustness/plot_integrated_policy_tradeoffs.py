from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

# =========================================================
# SETTINGS
# =========================================================

BASE_DIR = Path(Path(__file__).resolve().parent)

MAIN_OUTPUT_STEM = "Figure_Integrated_Policy_Tradeoff_Profiles"
SUPP_OUTPUT_STEM = "Supplementary_Figure_Tradeoff_Classification_Stability"

PNG_DPI = 1000

# ---------------------------------------------------------
# FONT SETUP
# ---------------------------------------------------------
# Try modern fonts in order; if not found, matplotlib default will be used.
preferred_fonts = [
    "Aptos",
    "Segoe UI",
    "Calibri",
    "Arial",
    "DejaVu Sans"
]

available_fonts = {f.name for f in fm.fontManager.ttflist}
chosen_font = None
for f in preferred_fonts:
    if f in available_fonts:
        chosen_font = f
        break

if chosen_font is not None:
    plt.rcParams["font.family"] = chosen_font

plt.rcParams["axes.unicode_minus"] = False

# =========================================================
# FIND INPUT FILE
# =========================================================

csv_candidates = list(BASE_DIR.glob("*.csv"))

tradeoff_file = None
for f in csv_candidates:
    if "Policy_Tradeoffs_Summary" in f.name:
        tradeoff_file = f
        break

# fallback: if not found by name, try the first csv
if tradeoff_file is None and len(csv_candidates) > 0:
    tradeoff_file = csv_candidates[0]

if tradeoff_file is None:
    raise FileNotFoundError(
        "No CSV file found in the target folder. "
        "Make sure the Policy_Tradeoffs_Summary CSV is in the same folder."
    )

print("Using input file:")
print(tradeoff_file)

# =========================================================
# READ DATA
# =========================================================

df = pd.read_csv(tradeoff_file)

required_columns = [
    "Policy",
    "Subset",
    "No Metric Worse and At Least One Better Share Percent",
    "Tradeoff Better and Worse Share Percent",
    "No Metric Better and At Least One Worse Share Percent",
    "All Four Metrics Numerically Negligible Share Percent",
]

missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(
        "The following required columns are missing from the CSV:\n"
        + "\n".join(missing)
    )

print("\nColumns detected correctly.")
print(df.head())

# =========================================================
# LABELS AND ORDERS
# =========================================================

policy_order = [
    "Policy_Adaptive_Admission_Control",
    "Policy_Protected_Evaluation",
    "Policy_Additional_Training_Time",
]

policy_labels = {
    "Policy_Adaptive_Admission_Control": "Adaptive Admission Control",
    "Policy_Protected_Evaluation": "Protected Evaluation",
    "Policy_Additional_Training_Time": "Additional Training Time",
}

categories = [
    (
        "No Metric Worse and At Least One Better Share Percent",
        "No metric worse + at least one better",
        "#A8D5BA",   # pastel green
    ),
    (
        "Tradeoff Better and Worse Share Percent",
        "Mixed better/worse trade-off",
        "#F6D6A8",   # pastel peach
    ),
    (
        "No Metric Better and At Least One Worse Share Percent",
        "No metric better + at least one worse",
        "#E9A8A8",   # pastel red
    ),
    (
        "All Four Metrics Numerically Negligible Share Percent",
        "All four metrics negligible",
        "#C9D4E3",   # pastel blue-gray
    ),
]

# =========================================================
# HELPER FUNCTION
# =========================================================

def style_axes(ax):
    ax.grid(axis="x", alpha=0.18, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=9)

# =========================================================
# FIGURE 1
# MAIN TEXT FIGURE
# =========================================================

main_subset = "A_512"

main_df = (
    df[df["Subset"] == main_subset]
    .set_index("Policy")
    .reindex(policy_order)
    .reset_index()
)

if main_df["Policy"].isnull().any():
    raise ValueError(
        f"Subset '{main_subset}' does not contain all three policies."
    )

fig, ax = plt.subplots(figsize=(11.8, 4.8))

y = np.arange(len(policy_order))
left = np.zeros(len(policy_order))

for col, label, color in categories:
    vals = main_df[col].astype(float).to_numpy()
    bars = ax.barh(
        y,
        vals,
        left=left,
        color=color,
        edgecolor="white",
        linewidth=1.0,
        height=0.62,
        label=label,
    )

    for i, (bar, v) in enumerate(zip(bars, vals)):
        if v >= 3:
            ax.text(
                left[i] + v / 2,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%",
                ha="center",
                va="center",
                fontsize=8.8,
                color="black",
            )
    left += vals

ax.set_yticks(y)
ax.set_yticklabels([policy_labels[p] for p in policy_order], fontsize=10)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of parameter cases (%)", fontsize=10)
ax.set_title(
    "System-Level Policy Trade-off Profiles under Parameter Uncertainty",
    fontsize=13,
    fontweight="bold",
    pad=12,
)

style_axes(ax)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=2,
    frameon=False,
    fontsize=9,
)

fig.subplots_adjust(left=0.28, right=0.98, top=0.86, bottom=0.28)

main_png = BASE_DIR / f"{MAIN_OUTPUT_STEM}.png"
main_pdf = BASE_DIR / f"{MAIN_OUTPUT_STEM}.pdf"
main_svg = BASE_DIR / f"{MAIN_OUTPUT_STEM}.svg"

fig.savefig(main_png, dpi=PNG_DPI, bbox_inches="tight")
fig.savefig(main_pdf, bbox_inches="tight")
fig.savefig(main_svg, bbox_inches="tight")
plt.close(fig)

# =========================================================
# FIGURE 2
# SUPPLEMENTARY FIGURE
# Stability across A_512 and B_512
# =========================================================

supp_df = df[df["Subset"].isin(["A_512", "B_512"])].copy()

rows = []
labels = []

for p in policy_order:
    for subset in ["A_512", "B_512"]:
        temp = supp_df[(supp_df["Policy"] == p) & (supp_df["Subset"] == subset)]
        if len(temp) == 0:
            raise ValueError(f"Missing data for policy '{p}' and subset '{subset}'.")
        rows.append(temp.iloc[0])
        labels.append(f"{policy_labels[p]} — {subset[0]}")

fig, ax = plt.subplots(figsize=(12.2, 7.1))

# custom y positions with visual gaps between policy groups
y_positions = np.array([5.2, 4.4, 3.0, 2.2, 0.8, 0.0])

left = np.zeros(len(rows))

for col, label, color in categories:
    vals = np.array([float(r[col]) for r in rows])
    bars = ax.barh(
        y_positions,
        vals,
        left=left,
        color=color,
        edgecolor="white",
        linewidth=1.0,
        height=0.58,
        label=label,
    )

    for i, (bar, v) in enumerate(zip(bars, vals)):
        if v >= 3:
            ax.text(
                left[i] + v / 2,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                color="black",
            )
    left += vals

ax.set_yticks(y_positions)
ax.set_yticklabels(labels, fontsize=9.6)
ax.set_xlim(0, 100)
ax.set_xlabel("Share of parameter cases (%)", fontsize=10)
ax.set_title(
    "Stability of System-Level Trade-off Classification Across Independent Parameter Blocks",
    fontsize=13,
    fontweight="bold",
    pad=12,
)

style_axes(ax)

# visual separators between the three policy groups
separator_1 = (4.4 + 3.0) / 2
separator_2 = (2.2 + 0.8) / 2
ax.axhline(separator_1, color="#B8B8B8", linewidth=1.0, linestyle="--", alpha=0.7)
ax.axhline(separator_2, color="#B8B8B8", linewidth=1.0, linestyle="--", alpha=0.7)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.11),
    ncol=2,
    frameon=False,
    fontsize=9,
)

fig.subplots_adjust(left=0.32, right=0.98, top=0.89, bottom=0.18)

supp_png = BASE_DIR / f"{SUPP_OUTPUT_STEM}.png"
supp_pdf = BASE_DIR / f"{SUPP_OUTPUT_STEM}.pdf"
supp_svg = BASE_DIR / f"{SUPP_OUTPUT_STEM}.svg"

fig.savefig(supp_png, dpi=PNG_DPI, bbox_inches="tight")
fig.savefig(supp_pdf, bbox_inches="tight")
fig.savefig(supp_svg, bbox_inches="tight")
plt.close(fig)

# =========================================================
# DONE
# =========================================================

print("\n======================================")
print("ALL FIGURES CREATED SUCCESSFULLY")
print("======================================")
print(f"Font used: {chosen_font if chosen_font else 'matplotlib default'}")

print("\nMain Text Figure:")
print(main_png)
print(main_pdf)
print(main_svg)

print("\nSupplementary Figure:")
print(supp_png)
print(supp_pdf)
print(supp_svg)