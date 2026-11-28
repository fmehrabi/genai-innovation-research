# ============================================================
# INTERNAL MODEL PERFORMANCE VALIDATION
# Compact 1×3 R² Figure
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

# Folder containing this Python script
base_dir = Path(__file__).resolve().parent

# CSV file
csv_path = base_dir / "Learning_Model_Performance.csv"

# Output files
png_path = base_dir / "Internal_Model_Performance_R2_Compact.png"
pdf_path = base_dir / "Internal_Model_Performance_R2_Compact.pdf"
svg_path = base_dir / "Internal_Model_Performance_R2_Compact.svg"


# ============================================================
# 2. CHECK INPUT FILE
# ============================================================

if not csv_path.exists():

    print("\nERROR: Learning_Model_Performance.csv was not found.")
    print("\nExpected location:")
    print(csv_path)

    print("\nCSV files found in this folder:")

    csv_files = list(base_dir.glob("*.csv"))

    if csv_files:
        for file in csv_files:
            print(" -", file.name)
    else:
        print(" No CSV files found.")

    raise FileNotFoundError(
        "Place Learning_Model_Performance.csv "
        "in the same folder as this Python script."
    )


# ============================================================
# 3. READ DATA
# ============================================================

df = pd.read_csv(csv_path)

print("\nCSV loaded successfully.")
print("Rows:", len(df))
print("Columns:", df.columns.tolist())


# ============================================================
# 4. REQUIRED COLUMNS
# ============================================================

required_columns = [
    "Policy",
    "Target",
    "Model",
    "R2"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 5. MODERN FONT
# ============================================================

available_fonts = {
    f.name
    for f in font_manager.fontManager.ttflist
}

preferred_fonts = [
    "Inter",
    "Aptos",
    "Segoe UI",
    "Arial",
    "DejaVu Sans"
]

selected_font = "DejaVu Sans"

for font_name in preferred_fonts:
    if font_name in available_fonts:
        selected_font = font_name
        break

print("Font used:", selected_font)


# ============================================================
# 6. GLOBAL STYLE
# ============================================================

BLACK = "#000000"

plt.rcParams.update({

    "font.family": selected_font,

    "font.size": 9.5,

    "text.color": BLACK,

    "axes.labelcolor": BLACK,

    "axes.edgecolor": BLACK,

    "axes.titlecolor": BLACK,

    "xtick.color": BLACK,

    "ytick.color": BLACK,

    "axes.titlesize": 10.5,

    "axes.labelsize": 10.5,

    "xtick.labelsize": 8.8,

    "ytick.labelsize": 9.2,

    "legend.fontsize": 9.2,

    # Publication-quality embedded fonts
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


# ============================================================
# 7. POLICY ORDER
# ============================================================

policy_order = [

    "Policy_Adaptive_Admission_Control",

    "Policy_Protected_Evaluation",

    "Policy_Additional_Training_Time"
]


policy_titles = {

    "Policy_Adaptive_Admission_Control":
        "Adaptive Admission Control",

    "Policy_Protected_Evaluation":
        "Protected Evaluation",

    "Policy_Additional_Training_Time":
        "Additional Training Time"
}


panel_letters = [
    "A",
    "B",
    "C"
]


# ============================================================
# 8. TARGET ORDER
# ============================================================

target_order = [

    "Target | UCP Time Average Improvement",

    "Target | HCEC Month 60 Improvement",

    "Target | VOKB Month 60 Improvement",

    "Target | AIP Month 60 Improvement"
]


# ============================================================
# 9. TARGET DISPLAY LABELS
# ============================================================

target_labels = {

    "Target | UCP Time Average Improvement":
        "Unresolved Candidate Pool",

    "Target | HCEC Month 60 Improvement":
        "Human Cognitive Evaluation Capability",

    "Target | VOKB Month 60 Improvement":
        "Validated Organizational Knowledge Base",

    "Target | AIP Month 60 Improvement":
        "Active Innovation Portfolio"
}


# ============================================================
# 10. MODEL ORDER
# ============================================================

models = [

    "Median Benchmark",

    "Linear Regression",

    "Regression Tree"
]


# ============================================================
# 11. COLOR PALETTE
# ============================================================

# Only markers are colored.
# ALL text remains pure black.

colors = {

    # Blue
    "Median Benchmark": "#3F73B5",

    # Pastel coral / peach
    "Linear Regression": "#F2A7A0",

    # Pastel mint green
    "Regression Tree": "#8FC9B5"
}


# ============================================================
# 12. MARKERS
# ============================================================

markers = {

    "Median Benchmark": "o",

    "Linear Regression": "s",

    "Regression Tree": "D"
}


# ============================================================
# 13. VERTICAL OFFSETS
# ============================================================

# Separate models slightly vertically
# to prevent overlap.

y_offsets = {

    "Median Benchmark": -0.14,

    "Linear Regression": 0.00,

    "Regression Tree": 0.14
}


# ============================================================
# 14. CREATE FIGURE
# ============================================================

fig, axes = plt.subplots(

    nrows=1,

    ncols=3,

    figsize=(13.0, 4.4),

    sharex=True,

    sharey=True
)

fig.patch.set_facecolor("white")


# ============================================================
# 15. DRAW PANELS
# ============================================================

for panel_index, (ax, policy, letter) in enumerate(

    zip(
        axes,
        policy_order,
        panel_letters
    )
):

    ax.set_facecolor("white")

    policy_data = df[
        df["Policy"] == policy
    ].copy()


    # ========================================================
    # 15.1 HORIZONTAL GUIDE LINES
    # ========================================================

    for i in range(len(target_order)):

        ax.axhline(

            y=i,

            color="#E8E8E8",

            linewidth=0.75,

            zorder=0
        )


    # ========================================================
    # 15.2 PLOT MODELS
    # ========================================================

    for model in models:

        x_values = []
        y_values = []

        for i, target in enumerate(target_order):

            row = policy_data[

                (policy_data["Target"] == target)

                &

                (policy_data["Model"] == model)
            ]


            if row.empty:

                print(
                    "WARNING: Missing row -> "
                    f"{policy} | {target} | {model}"
                )

                continue


            r2_value = float(
                row["R2"].iloc[0]
            )


            x_values.append(
                r2_value
            )


            y_values.append(
                i + y_offsets[model]
            )


        # ====================================================
        # POINTS
        # ====================================================

        ax.scatter(

            x_values,

            y_values,

            s=68,

            color=colors[model],

            marker=markers[model],

            edgecolor="white",

            linewidth=1.0,

            label=model,

            zorder=5
        )


        # ====================================================
        # NUMERIC LABELS
        # ====================================================

        for x, y in zip(
            x_values,
            y_values
        ):

            # ------------------------------------------------
            # Regression Tree:
            # label LEFT of point
            # ------------------------------------------------

            if model == "Regression Tree":

                label_x = x - 0.026

                horizontal_alignment = "right"


            # ------------------------------------------------
            # Median + Linear:
            # label RIGHT of point
            # ------------------------------------------------

            else:

                label_x = x + 0.026

                horizontal_alignment = "left"


            ax.text(

                label_x,

                y,

                f"{x:.2f}",

                va="center",

                ha=horizontal_alignment,

                fontsize=8.4,

                fontweight="medium",

                color=BLACK,

                zorder=6
            )


    # ========================================================
    # 15.3 ZERO REFERENCE LINE
    # ========================================================

    ax.axvline(

        x=0,

        color="#BDBDBD",

        linewidth=0.9,

        linestyle=(0, (3, 3)),

        zorder=1
    )


    # ========================================================
    # 15.4 VERTICAL GRID
    # ========================================================

    ax.grid(

        axis="x",

        color="#EAEAEA",

        linewidth=0.7,

        linestyle="-",

        zorder=0
    )


    # ========================================================
    # 15.5 PANEL TITLE
    # ========================================================

    ax.set_title(

        f"({letter})  {policy_titles[policy]}",

        loc="left",

        pad=11,

        fontsize=10.5,

        fontweight="semibold",

        color=BLACK
    )


    # ========================================================
    # 15.6 Y AXIS
    # ========================================================

    ax.set_yticks(
        range(len(target_order))
    )


    # Full names only in Panel A
    if panel_index == 0:

        ax.set_yticklabels(

            [
                target_labels[target]
                for target in target_order
            ],

            color=BLACK
        )


    # Hide repeated outcome names
    # in Panels B and C
    else:

        ax.tick_params(

            axis="y",

            labelleft=False
        )


    # First outcome at top
    ax.invert_yaxis()


    # ========================================================
    # 15.7 X AXIS
    # ========================================================

    ax.set_xlim(
        -0.15,
        1.02
    )


    ax.set_xticks([
        0.0,
        0.2,
        0.4,
        0.6,
        0.8,
        1.0
    ])


    # ========================================================
    # 15.8 TICKS
    # ========================================================

    ax.tick_params(

        axis="x",

        colors=BLACK,

        length=0,

        pad=5
    )


    ax.tick_params(

        axis="y",

        colors=BLACK,

        length=0,

        pad=8
    )


    # ========================================================
    # 15.9 REMOVE PANEL BORDERS
    # ========================================================

    for spine in ax.spines.values():

        spine.set_visible(False)


# ============================================================
# 16. COMMON X AXIS LABEL
# ============================================================

fig.supxlabel(

    "Coefficient of Determination (R²)",

    x=0.60,

    y=0.105,

    fontsize=10.5,

    fontweight="medium",

    color=BLACK
)


# ============================================================
# 17. SHARED LEGEND
# ============================================================

handles, labels = (
    axes[0].get_legend_handles_labels()
)


legend = fig.legend(

    handles,

    labels,

    loc="lower center",

    bbox_to_anchor=(0.60, 0.005),

    ncol=3,

    frameon=False,

    handletextpad=0.6,

    columnspacing=2.2,

    fontsize=9.2
)


# Make all legend text pure black
for text in legend.get_texts():

    text.set_color(BLACK)


# ============================================================
# 18. COMPACT SPACING
# ============================================================

plt.subplots_adjust(

    # Enough room for full outcome names
    left=0.255,

    right=0.985,

    top=0.88,

    bottom=0.24,

    # Small gap between panels
    wspace=0.11
)


# ============================================================
# 19. PANEL SEPARATORS
# ============================================================

# Get panel positions after layout adjustment
pos_A = axes[0].get_position()
pos_B = axes[1].get_position()
pos_C = axes[2].get_position()


# ------------------------------------------------------------
# Separator between A and B
# ------------------------------------------------------------

separator_AB = (
    pos_A.x1 + pos_B.x0
) / 2


# ------------------------------------------------------------
# Separator between B and C
# ------------------------------------------------------------

separator_BC = (
    pos_B.x1 + pos_C.x0
) / 2


# ------------------------------------------------------------
# Vertical extent of separators
# ------------------------------------------------------------

separator_bottom = pos_A.y0 - 0.015

separator_top = pos_A.y1 + 0.035


# ------------------------------------------------------------
# A | B
# ------------------------------------------------------------

fig.add_artist(

    Line2D(

        [separator_AB, separator_AB],

        [separator_bottom, separator_top],

        transform=fig.transFigure,

        color="#000000",

        linewidth=0.8,

        alpha=0.30,

        zorder=10
    )
)


# ------------------------------------------------------------
# B | C
# ------------------------------------------------------------

fig.add_artist(

    Line2D(

        [separator_BC, separator_BC],

        [separator_bottom, separator_top],

        transform=fig.transFigure,

        color="#000000",

        linewidth=0.8,

        alpha=0.30,

        zorder=10
    )
)


# ============================================================
# 20. SAVE PNG
# ============================================================

plt.savefig(

    png_path,

    dpi=600,

    bbox_inches="tight",

    facecolor="white"
)


# ============================================================
# 21. SAVE PDF
# ============================================================

plt.savefig(

    pdf_path,

    bbox_inches="tight",

    facecolor="white"
)


# ============================================================
# 22. SAVE SVG
# ============================================================

plt.savefig(

    svg_path,

    bbox_inches="tight",

    facecolor="white"
)


# ============================================================
# 23. SHOW FIGURE
# ============================================================

plt.show()


# ============================================================
# 24. CONFIRM OUTPUT
# ============================================================

print("\nDone.")

print("\nGenerated files:")

print("PNG:", png_path)

print("PDF:", pdf_path)

print("SVG:", svg_path)