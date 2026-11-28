# ============================================================
# INTERNAL TEST — PREDICTED VS. SIMULATED POLICY EFFECTS
# Supplementary Figure: 4 × 3 Panels
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

base_dir = Path(__file__).resolve().parent

# Primary expected filename
csv_path = base_dir / "Learning_Test_Predictions.csv"

# If Windows renamed it, for example:
# Learning_Test_Predictions(1).csv
if not csv_path.exists():

    matches = list(
        base_dir.glob("Learning_Test_Predictions*.csv")
    )

    if len(matches) == 1:

        csv_path = matches[0]

        print(
            "Using:",
            csv_path.name
        )

    elif len(matches) > 1:

        print("\nMultiple matching CSV files were found:")

        for file in matches:
            print(" -", file.name)

        raise FileNotFoundError(
            "Please keep only the correct "
            "Learning_Test_Predictions CSV file "
            "or rename it to Learning_Test_Predictions.csv."
        )

    else:

        raise FileNotFoundError(
            "\nLearning_Test_Predictions.csv "
            "was not found in:\n"
            f"{base_dir}"
        )


# ============================================================
# 2. OUTPUT PATHS
# ============================================================

png_path = (
    base_dir /
    "Supplementary_Predicted_vs_Simulated_Internal_Test.png"
)

pdf_path = (
    base_dir /
    "Supplementary_Predicted_vs_Simulated_Internal_Test.pdf"
)

svg_path = (
    base_dir /
    "Supplementary_Predicted_vs_Simulated_Internal_Test.svg"
)


# ============================================================
# 3. READ DATA
# ============================================================

df = pd.read_csv(csv_path)

print("\nCSV loaded successfully.")
print("Rows:", len(df))
print("Columns:")
print(df.columns.tolist())


# ============================================================
# 4. REQUIRED COLUMNS
# ============================================================

required_columns = [

    "Policy",

    "Target",

    "Actual",

    "Linear Regression Prediction",

    "Regression Tree Prediction"
]


missing_columns = [

    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 5. CHECK EXPECTED NUMBER OF PROBLEMS
# ============================================================

problem_counts = (
    df
    .groupby(["Policy", "Target"])
    .size()
)


print(
    "\nNumber of Policy–Outcome problems:",
    len(problem_counts)
)


print(
    "Internal Test samples per problem:",
    sorted(problem_counts.unique())
)


# ============================================================
# 6. MODERN FONT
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


print(
    "Font used:",
    selected_font
)


# ============================================================
# 7. GLOBAL STYLE
# ============================================================

BLACK = "#000000"


plt.rcParams.update({

    "font.family": selected_font,

    "font.size": 8.8,

    "text.color": BLACK,

    "axes.labelcolor": BLACK,

    "axes.titlecolor": BLACK,

    "xtick.color": BLACK,

    "ytick.color": BLACK,

    "axes.titlesize": 10.5,

    "axes.labelsize": 9.5,

    "xtick.labelsize": 7.8,

    "ytick.labelsize": 7.8,

    "legend.fontsize": 9,

    "pdf.fonttype": 42,

    "ps.fonttype": 42
})


# ============================================================
# 8. POLICY ORDER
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


# ============================================================
# 9. OUTCOME ORDER
# ============================================================

target_order = [

    "Target | UCP Time Average Improvement",

    "Target | HCEC Month 60 Improvement",

    "Target | VOKB Month 60 Improvement",

    "Target | AIP Month 60 Improvement"
]


# ============================================================
# 10. ROW LABELS
# ============================================================

row_labels = {

    "Target | UCP Time Average Improvement":
        "Unresolved Candidate\nPool",

    "Target | HCEC Month 60 Improvement":
        "Human Cognitive\nEvaluation Capability",

    "Target | VOKB Month 60 Improvement":
        "Validated Organizational\nKnowledge Base",

    "Target | AIP Month 60 Improvement":
        "Active Innovation\nPortfolio"
}


# ============================================================
# 11. COLOR PALETTE
# ============================================================

# Pastel coral
LINEAR_COLOR = "#F2A7A0"

# Slightly darker border
LINEAR_EDGE = "#D98780"

# Pastel mint green
TREE_COLOR = "#8FC9B5"

# Slightly darker border
TREE_EDGE = "#66A88F"


# ============================================================
# 12. R² FUNCTION
# ============================================================

def calculate_r2(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    ss_res = np.sum(
        (actual - predicted) ** 2
    )

    ss_tot = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    if ss_tot == 0:
        return np.nan

    return 1 - (
        ss_res / ss_tot
    )


# ============================================================
# 13. CREATE 4 × 3 FIGURE
# ============================================================

fig, axes = plt.subplots(

    nrows=4,

    ncols=3,

    figsize=(12.4, 13.3),

    facecolor="white"
)


# ============================================================
# 14. PANEL LETTERS
# ============================================================

panel_letters = list(
    "ABCDEFGHIJKL"
)


panel_number = 0


# ============================================================
# 15. DRAW 12 PANELS
# ============================================================

for row_index, target in enumerate(target_order):

    for col_index, policy in enumerate(policy_order):

        ax = axes[
            row_index,
            col_index
        ]


        # ----------------------------------------------------
        # Select current Policy–Outcome problem
        # ----------------------------------------------------

        subset = df[

            (df["Policy"] == policy)

            &

            (df["Target"] == target)

        ].copy()


        if subset.empty:

            raise ValueError(

                "No data found for:\n"
                f"{policy}\n"
                f"{target}"
            )


        # ----------------------------------------------------
        # Extract actual and predicted values
        # ----------------------------------------------------

        actual = subset[
            "Actual"
        ].to_numpy(
            dtype=float
        )


        linear_prediction = subset[
            "Linear Regression Prediction"
        ].to_numpy(
            dtype=float
        )


        tree_prediction = subset[
            "Regression Tree Prediction"
        ].to_numpy(
            dtype=float
        )


        # ----------------------------------------------------
        # R²
        # ----------------------------------------------------

        linear_r2 = calculate_r2(

            actual,

            linear_prediction
        )


        tree_r2 = calculate_r2(

            actual,

            tree_prediction
        )


        # ----------------------------------------------------
        # SAME X AND Y SCALE WITHIN EACH PANEL
        # ----------------------------------------------------

        all_values = np.concatenate([

            actual,

            linear_prediction,

            tree_prediction
        ])


        minimum = np.nanmin(
            all_values
        )


        maximum = np.nanmax(
            all_values
        )


        value_range = (
            maximum - minimum
        )


        if value_range == 0:

            value_range = 1.0


        padding = (
            value_range * 0.07
        )


        lower_limit = (
            minimum - padding
        )


        upper_limit = (
            maximum + padding
        )


        # ----------------------------------------------------
        # LINEAR REGRESSION
        # ----------------------------------------------------

        ax.scatter(

            actual,

            linear_prediction,

            s=19,

            marker="o",

            facecolor=LINEAR_COLOR,

            edgecolor=LINEAR_EDGE,

            linewidth=0.30,

            alpha=0.64,

            zorder=3
        )


        # ----------------------------------------------------
        # REGRESSION TREE
        # ----------------------------------------------------

        ax.scatter(

            actual,

            tree_prediction,

            s=20,

            marker="s",

            facecolor=TREE_COLOR,

            edgecolor=TREE_EDGE,

            linewidth=0.30,

            alpha=0.62,

            zorder=3
        )


        # ----------------------------------------------------
        # 1:1 REFERENCE LINE
        # ----------------------------------------------------

        ax.plot(

            [
                lower_limit,
                upper_limit
            ],

            [
                lower_limit,
                upper_limit
            ],

            color=BLACK,

            linewidth=0.9,

            linestyle=(0, (4, 3)),

            alpha=0.65,

            zorder=2
        )


        # ----------------------------------------------------
        # LIMITS
        # ----------------------------------------------------

        ax.set_xlim(

            lower_limit,

            upper_limit
        )


        ax.set_ylim(

            lower_limit,

            upper_limit
        )


        # Keep each panel geometrically square
        ax.set_box_aspect(1)


        # ----------------------------------------------------
        # R² ANNOTATION
        # ----------------------------------------------------

        r2_text = (

            f"Linear  R² = {linear_r2:.2f}\n"

            f"Tree     R² = {tree_r2:.2f}"
        )


        ax.text(

            0.035,

            0.965,

            r2_text,

            transform=ax.transAxes,

            ha="left",

            va="top",

            fontsize=7.7,

            color=BLACK,

            linespacing=1.25,

            bbox=dict(

                boxstyle="round,pad=0.22",

                facecolor="white",

                edgecolor="none",

                alpha=0.82
            ),

            zorder=5
        )


        # ----------------------------------------------------
        # PANEL LETTER A–L
        # ----------------------------------------------------

        ax.text(

            0.965,

            0.035,

            panel_letters[
                panel_number
            ],

            transform=ax.transAxes,

            ha="right",

            va="bottom",

            fontsize=9,

            fontweight="bold",

            color=BLACK,

            zorder=6
        )


        panel_number += 1


        # ----------------------------------------------------
        # POLICY TITLES — TOP ROW ONLY
        # ----------------------------------------------------

        if row_index == 0:

            ax.set_title(

                policy_titles[
                    policy
                ],

                fontsize=10.5,

                fontweight="semibold",

                color=BLACK,

                pad=12
            )


        # ----------------------------------------------------
        # GRID
        # ----------------------------------------------------

        ax.grid(

            True,

            color="#EAEAEA",

            linewidth=0.60,

            linestyle="-",

            zorder=0
        )


        # ----------------------------------------------------
        # REMOVE PANEL BORDERS
        # ----------------------------------------------------

        for spine in ax.spines.values():

            spine.set_visible(
                False
            )


        # ----------------------------------------------------
        # TICKS
        # ----------------------------------------------------

        ax.tick_params(

            axis="both",

            colors=BLACK,

            length=2.5,

            width=0.65
        )


# ============================================================
# 16. COMMON X AND Y LABELS
# ============================================================

fig.supxlabel(

    "Simulated policy effect",

    fontsize=10.5,

    fontweight="medium",

    color=BLACK,

    x=0.595,

    y=0.072
)


fig.supylabel(

    "Predicted policy effect",

    fontsize=10.5,

    fontweight="medium",

    color=BLACK,

    x=0.055,

    y=0.535
)


# ============================================================
# 17. SPACING
# ============================================================

plt.subplots_adjust(

    left=0.205,

    right=0.985,

    top=0.925,

    bottom=0.125,

    wspace=0.18,

    hspace=0.29
)


# ============================================================
# 18. OUTCOME ROW LABELS
# ============================================================

# Must be calculated AFTER subplot spacing

for row_index, target in enumerate(
    target_order
):

    position = axes[
        row_index,
        0
    ].get_position()


    row_center = (

        position.y0
        +
        position.y1

    ) / 2


    fig.text(

        0.075,

        row_center,

        row_labels[
            target
        ],

        ha="left",

        va="center",

        fontsize=8.7,

        fontweight="semibold",

        color=BLACK,

        linespacing=1.25
    )


# ============================================================
# 19. SHARED LEGEND
# ============================================================

legend_handles = [

    Line2D(

        [0],

        [0],

        marker="o",

        linestyle="None",

        markerfacecolor=LINEAR_COLOR,

        markeredgecolor=LINEAR_EDGE,

        markeredgewidth=0.5,

        markersize=7,

        label="Linear Regression"
    ),


    Line2D(

        [0],

        [0],

        marker="s",

        linestyle="None",

        markerfacecolor=TREE_COLOR,

        markeredgecolor=TREE_EDGE,

        markeredgewidth=0.5,

        markersize=7,

        label="Regression Tree"
    ),


    Line2D(

        [0, 1],

        [0, 1],

        color=BLACK,

        linewidth=0.9,

        linestyle=(0, (4, 3)),

        alpha=0.65,

        label="1:1 Reference"
    )
]


legend = fig.legend(

    handles=legend_handles,

    loc="lower center",

    bbox_to_anchor=(
        0.595,
        0.018
    ),

    ncol=3,

    frameon=False,

    fontsize=9,

    handletextpad=0.6,

    columnspacing=2.2
)


# Force all legend text to black
for text in legend.get_texts():

    text.set_color(
        BLACK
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
# 23. DISPLAY
# ============================================================

plt.show()


# ============================================================
# 24. CONFIRM OUTPUT
# ============================================================

print(
    "\nDone."
)


print(
    "\nGenerated files:"
)


print(
    "PNG:",
    png_path
)


print(
    "PDF:",
    pdf_path
)


print(
    "SVG:",
    svg_path
)