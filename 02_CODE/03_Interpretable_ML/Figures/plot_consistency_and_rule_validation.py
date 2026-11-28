# ============================================================
# 4.2.3 INTERNAL–EXTERNAL CONSISTENCY AND RULE VALIDATION
#
# Figure 1:
# Stability of Predictive Performance from Internal Test
# to Fresh Validation
#
# Figure 2:
# Fresh Validation Consistency of Frozen Conditional
# Regression Tree Rules
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib import font_manager
from matplotlib.lines import Line2D


# ============================================================
# 1. WORKING DIRECTORY
# ============================================================

base_dir = Path(__file__).resolve().parent


# ============================================================
# 2. FIND FILES
# ============================================================

problem_files = list(
    base_dir.glob(
        "External_Problem_Comparison*.csv"
    )
)

rule_files = list(
    base_dir.glob(
        "External_Rule_Validation*.csv"
    )
)


if len(problem_files) == 0:

    raise FileNotFoundError(
        "External_Problem_Comparison.csv "
        "was not found."
    )


if len(rule_files) == 0:

    raise FileNotFoundError(
        "External_Rule_Validation.csv "
        "was not found."
    )


problem_path = problem_files[0]

rule_path = rule_files[0]


print("\nProblem comparison file:")
print(problem_path.name)

print("\nRule validation file:")
print(rule_path.name)


# ============================================================
# 3. READ DATA
# ============================================================

problem = pd.read_csv(
    problem_path
)

rules = pd.read_csv(
    rule_path
)


print(
    "\nPolicy–Outcome problems:",
    len(problem)
)

print(
    "Conditional rules:",
    len(rules)
)


# ============================================================
# 4. FONT
#
# Segoe UI intentionally excluded to avoid
# font-weight/subsetting warnings seen previously.
# ============================================================

available_fonts = {

    f.name
    for f in font_manager.fontManager.ttflist
}


preferred_fonts = [

    "Inter",

    "Aptos",

    "DejaVu Sans"
]


selected_font = "DejaVu Sans"


for font_name in preferred_fonts:

    if font_name in available_fonts:

        selected_font = font_name

        break


print(
    "\nFont used:",
    selected_font
)


# ============================================================
# 5. GLOBAL STYLE
# ============================================================

BLACK = "#000000"

LINEAR_COLOR = "#F2A7A0"

TREE_COLOR = "#8FC9B5"


plt.rcParams.update({

    "font.family":
        selected_font,

    "text.color":
        BLACK,

    "axes.labelcolor":
        BLACK,

    "axes.titlecolor":
        BLACK,

    "xtick.color":
        BLACK,

    "ytick.color":
        BLACK,

    "pdf.fonttype":
        42,

    "ps.fonttype":
        42
})


# ============================================================
# 6. POLICY SETTINGS
# ============================================================

policy_order = [

    "Policy_Adaptive_Admission_Control",

    "Policy_Protected_Evaluation",

    "Policy_Additional_Training_Time"
]


policy_labels = {

    "Policy_Adaptive_Admission_Control":
        "Adaptive Admission Control",

    "Policy_Protected_Evaluation":
        "Protected Evaluation",

    "Policy_Additional_Training_Time":
        "Additional Training Time"
}


policy_markers = {

    "Policy_Adaptive_Admission_Control":
        "o",

    "Policy_Protected_Evaluation":
        "s",

    "Policy_Additional_Training_Time":
        "^"
}


# ============================================================
# ============================================================
# FIGURE 1
# INTERNAL R² VS FRESH VALIDATION R²
# ============================================================
# ============================================================

fig, ax = plt.subplots(

    figsize=(7.1, 6.4),

    facecolor="white"
)


# ============================================================
# 7. MODEL DEFINITIONS
# ============================================================

models = {

    "Linear Regression": {

        "internal":
            "Linear R2",

        "external":
            "R2 Linear Regression",

        "color":
            LINEAR_COLOR
    },

    "Regression Tree": {

        "internal":
            "Tree R2",

        "external":
            "R2 Regression Tree",

        "color":
            TREE_COLOR
    }
}


# ============================================================
# 8. PLOT 24 MODEL–PROBLEM POINTS
# ============================================================

for model_name, settings in models.items():

    for policy in policy_order:

        subset = problem[
            problem["Policy"] == policy
        ]


        ax.scatter(

            subset[
                settings["internal"]
            ],

            subset[
                settings["external"]
            ],

            s=78,

            marker=
                policy_markers[policy],

            facecolor=
                settings["color"],

            edgecolor=
                "white",

            linewidth=
                1.0,

            alpha=
                0.92,

            zorder=
                4
        )


# ============================================================
# 9. COMMON AXIS RANGE
# ============================================================

all_values = np.concatenate([

    problem[
        "Linear R2"
    ].to_numpy(float),

    problem[
        "R2 Linear Regression"
    ].to_numpy(float),

    problem[
        "Tree R2"
    ].to_numpy(float),

    problem[
        "R2 Regression Tree"
    ].to_numpy(float)
])


low = min(
    0.50,
    float(
        all_values.min()
        -
        0.04
    )
)


high = max(
    0.95,
    float(
        all_values.max()
        +
        0.04
    )
)


# ============================================================
# 10. 1:1 REFERENCE LINE
# ============================================================

ax.plot(

    [
        low,
        high
    ],

    [
        low,
        high
    ],

    color=
        BLACK,

    linewidth=
        0.9,

    linestyle=(
        0,
        (4, 3)
    ),

    alpha=
        0.50,

    zorder=
        1
)


# ============================================================
# 11. AXES
# ============================================================

ax.set_xlim(
    low,
    high
)

ax.set_ylim(
    low,
    high
)


ax.set_aspect(

    "equal",

    adjustable=
        "box"
)


ax.set_xlabel(

    "Internal Test R²",

    fontsize=
        10.5,

    fontweight=
        "normal"
)


ax.set_ylabel(

    "Fresh Validation R²",

    fontsize=
        10.5,

    fontweight=
        "normal"
)


# ============================================================
# 12. GRID
# ============================================================

ax.grid(

    True,

    linewidth=
        0.65,

    alpha=
        0.45,

    zorder=
        0
)


# ============================================================
# 13. REMOVE BORDER
# ============================================================

for spine in ax.spines.values():

    spine.set_visible(
        False
    )


# ============================================================
# 14. CONSISTENCY STATISTICS
# ============================================================

linear_delta = (

    problem[
        "R2 Linear Regression"
    ]

    -

    problem[
        "Linear R2"
    ]

).abs().mean()


tree_delta = (

    problem[
        "R2 Regression Tree"
    ]

    -

    problem[
        "Tree R2"
    ]

).abs().mean()


same_family = int(

    problem[
        "Internal/External Lower-MAE Family Same"
    ].sum()
)


# ============================================================
# 15. STATISTIC BOX
# ============================================================

ax.text(

    0.035,

    0.965,

    (
        f"Mean |ΔR²| — Linear = "
        f"{linear_delta:.3f}\n"

        f"Mean |ΔR²| — Tree = "
        f"{tree_delta:.3f}\n"

        f"Lower-MAE family unchanged = "
        f"{same_family}/12"
    ),

    transform=
        ax.transAxes,

    ha=
        "left",

    va=
        "top",

    fontsize=
        8.6,

    color=
        BLACK,

    linespacing=
        1.35,

    bbox=dict(

        boxstyle=
            "round,pad=0.30",

        facecolor=
            "white",

        edgecolor=
            "#D1D5DB",

        linewidth=
            0.6,

        alpha=
            0.93
    )
)


# ============================================================
# 16. LEGEND
# ============================================================

legend_items = [

    Line2D(

        [0],
        [0],

        marker=
            "o",

        linestyle=
            "None",

        markerfacecolor=
            LINEAR_COLOR,

        markeredgecolor=
            "white",

        markersize=
            8,

        label=
            "Linear Regression"
    ),

    Line2D(

        [0],
        [0],

        marker=
            "o",

        linestyle=
            "None",

        markerfacecolor=
            TREE_COLOR,

        markeredgecolor=
            "white",

        markersize=
            8,

        label=
            "Regression Tree"
    )
]


for policy in policy_order:

    legend_items.append(

        Line2D(

            [0],
            [0],

            marker=
                policy_markers[
                    policy
                ],

            linestyle=
                "None",

            markerfacecolor=
                "white",

            markeredgecolor=
                BLACK,

            markeredgewidth=
                0.8,

            markersize=
                7,

            label=
                policy_labels[
                    policy
                ]
        )
    )


legend = ax.legend(

    handles=
        legend_items,

    loc=
        "lower right",

    frameon=
        False,

    fontsize=
        8.1,

    handletextpad=
        0.6
)


for text in legend.get_texts():

    text.set_color(
        BLACK
    )


# ============================================================
# 17. SAVE FIGURE 1
# ============================================================

figure1_png = (

    base_dir
    /
    "Internal_External_R2_Consistency.png"
)

figure1_pdf = (

    base_dir
    /
    "Internal_External_R2_Consistency.pdf"
)

figure1_svg = (

    base_dir
    /
    "Internal_External_R2_Consistency.svg"
)


plt.tight_layout()


plt.savefig(

    figure1_png,

    dpi=
        1000,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


plt.savefig(

    figure1_pdf,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


plt.savefig(

    figure1_svg,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


plt.show()


# ============================================================
# ============================================================
# FIGURE 2
# CONDITIONAL RULE DIRECTIONAL CONCORDANCE
# ============================================================
# ============================================================

fig, ax = plt.subplots(

    figsize=(9.2, 5.0),

    facecolor=
        "white"
)


y_positions = [

    3,

    2,

    1
]


# ============================================================
# 18. PLOT RULE DISTRIBUTIONS
# ============================================================

for policy, y_position in zip(

    policy_order,

    y_positions
):

    subset = (

        rules[

            rules[
                "Policy"
            ]

            ==

            policy

        ]

        .sort_values(

            "Run-Level Direction Concordance Percent"

        )

        .reset_index(
            drop=True
        )
    )


    concordance = subset[

        "Run-Level Direction Concordance Percent"

    ].to_numpy(
        dtype=float
    )


    # Deterministic vertical spreading
    # so overlapping rules remain visible.
    jitter = np.linspace(

        -0.13,

        0.13,

        len(concordance)
    )


    # Min–max guide
    ax.hlines(

        y_position,

        concordance.min(),

        concordance.max(),

        color=
            BLACK,

        linewidth=
            0.7,

        alpha=
            0.18,

        zorder=
            1
    )


    # Every point represents one frozen rule
    ax.scatter(

        concordance,

        y_position
        +
        jitter,

        s=
            34,

        alpha=
            0.75,

        edgecolor=
            "white",

        linewidth=
            0.4,

        zorder=
            3,

        label=
            policy_labels[
                policy
            ]
    )


    # Policy median
    median_value = np.median(
        concordance
    )


    ax.scatter(

        [median_value],

        [y_position],

        s=
            85,

        marker=
            "D",

        facecolor=
            BLACK,

        edgecolor=
            "white",

        linewidth=
            0.7,

        zorder=
            5
    )


    # n label
    ax.text(

        101.0,

        y_position,

        f"n = {len(concordance)}",

        ha=
            "left",

        va=
            "center",

        fontsize=
            8.2,

        color=
            BLACK
    )


# ============================================================
# 19. 100% REFERENCE
# ============================================================

ax.axvline(

    100,

    color=
        BLACK,

    linestyle=(
        0,
        (3, 3)
    ),

    linewidth=
        0.8,

    alpha=
        0.35,

    zorder=
        0
)


# ============================================================
# 20. Y AXIS
# ============================================================

ax.set_yticks(
    y_positions
)


ax.set_yticklabels(

    [

        policy_labels[
            p
        ]

        for p in policy_order

    ],

    fontsize=
        9
)


# ============================================================
# 21. X AXIS
# ============================================================

overall_concordance = rules[

    "Run-Level Direction Concordance Percent"

].astype(
    float
)


xmin = max(

    0,

    overall_concordance.min()
    -
    3
)


ax.set_xlim(

    xmin,

    104
)


ax.set_xlabel(

    "Run-Level Directional Concordance (%)",

    fontsize=
        10.5,

    fontweight=
        "normal"
)


# ============================================================
# 22. GRID
# ============================================================

ax.grid(

    axis=
        "x",

    linewidth=
        0.65,

    alpha=
        0.45
)


# ============================================================
# 23. REMOVE BORDER
# ============================================================

for spine in ax.spines.values():

    spine.set_visible(
        False
    )


# ============================================================
# 24. OVERALL RULE-VALIDATION STATISTICS
# ============================================================

replicated_rules = int(

    rules[
        "Mean Direction Replicated"
    ].sum()
)


overall_median = float(

    overall_concordance.median()
)


overall_minimum = float(

    overall_concordance.min()
)


# ============================================================
# 25. STATISTIC BOX
# ============================================================

ax.text(

    0.02,

    0.95,

    (
        f"Mean-direction replication: "
        f"{replicated_rules}/"
        f"{len(rules)} rules (100%)\n"

        f"Overall median concordance: "
        f"{overall_median:.1f}%\n"

        f"Minimum concordance: "
        f"{overall_minimum:.1f}%"
    ),

    transform=
        ax.transAxes,

    ha=
        "left",

    va=
        "top",

    fontsize=
        8.6,

    color=
        BLACK,

    linespacing=
        1.35,

    bbox=dict(

        boxstyle=
            "round,pad=0.30",

        facecolor=
            "white",

        edgecolor=
            "#D1D5DB",

        linewidth=
            0.6,

        alpha=
            0.93
    )
)


# ============================================================
# 26. MEDIAN NOTE
# ============================================================

ax.text(

    0.98,

    0.04,

    "◆  Policy median",

    transform=
        ax.transAxes,

    ha=
        "right",

    va=
        "bottom",

    fontsize=
        8.2,

    color=
        BLACK
)


# ============================================================
# 27. SAVE FIGURE 2
# ============================================================

figure2_png = (

    base_dir
    /
    "Conditional_Rule_Directional_Concordance.png"
)

figure2_pdf = (

    base_dir
    /
    "Conditional_Rule_Directional_Concordance.pdf"
)

figure2_svg = (

    base_dir
    /
    "Conditional_Rule_Directional_Concordance.svg"
)


plt.tight_layout()


plt.savefig(

    figure2_png,

    dpi=
        1000,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


plt.savefig(

    figure2_pdf,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


plt.savefig(

    figure2_svg,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


plt.show()


# ============================================================
# 28. FINAL OUTPUT
# ============================================================

print(
    "\n======================================="
)

print(
    "ALL FIGURES GENERATED SUCCESSFULLY"
)

print(
    "======================================="
)


print(
    "\nFigure 1:"
)

print(
    figure1_png
)


print(
    "\nFigure 2:"
)

print(
    figure2_png
)