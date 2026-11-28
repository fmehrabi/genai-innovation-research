# ============================================================
# 5.3 INTERPRETABLE MACHINE LEARNING RESULTS
#
# Main Figure:
# Standardized Linear Regression Effects Across
# Policies and Outcomes
#
# Source:
# Linear_Effect_Summary.csv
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

base_dir = Path(
    Path(__file__).resolve().parent
)


# ============================================================
# 2. FIND INPUT FILE
# ============================================================

files = list(
    base_dir.glob(
        "Linear_Effect_Summary*.csv"
    )
)

if len(files) == 0:
    raise FileNotFoundError(
        "Linear_Effect_Summary.csv was not found."
    )

input_path = files[0]

print("\nInput file:")
print(input_path.name)


# ============================================================
# 3. READ DATA
# ============================================================

df = pd.read_csv(
    input_path
)

print("\nRows:", len(df))


# ============================================================
# 4. BASIC DATA CHECKS
# ============================================================

required_columns = [
    "Policy",
    "Target",
    "Predictor",
    "Standardized Coefficient",
    "Absolute Standardized Coefficient",
    "Direction",
    "Absolute Rank Within Problem"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Missing required column: {column}"
        )


if len(df) != 72:

    print(
        "\nWARNING:"
        f" Expected 72 rows but found {len(df)}."
    )


problem_count = (
    df[
        ["Policy", "Target"]
    ]
    .drop_duplicates()
    .shape[0]
)

print(
    "Policy–Outcome problems:",
    problem_count
)


# ============================================================
# 5. POLICY ORDER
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


# ============================================================
# 6. POLICY COLORS
# Same colors used in previous Results figures
# ============================================================

policy_colors = {

    "Policy_Adaptive_Admission_Control":
        "#E754A6",

    "Policy_Protected_Evaluation":
        "#E76F51",

    "Policy_Additional_Training_Time":
        "#66A9FF"
}


policy_markers = {

    "Policy_Adaptive_Admission_Control":
        "o",

    "Policy_Protected_Evaluation":
        "s",

    "Policy_Additional_Training_Time":
        "D"
}


# ============================================================
# 7. TARGET ORDER
# ============================================================

target_order = [

    "Target | UCP Time Average Improvement",

    "Target | HCEC Month 60 Improvement",

    "Target | VOKB Month 60 Improvement",

    "Target | AIP Month 60 Improvement"
]


target_titles = {

    "Target | UCP Time Average Improvement":
        "Unresolved Candidate Pool",

    "Target | HCEC Month 60 Improvement":
        "Human Cognitive Evaluation Capability",

    "Target | VOKB Month 60 Improvement":
        "Validated Organizational Knowledge Base",

    "Target | AIP Month 60 Improvement":
        "Active Innovation Portfolio"
}


panel_letters = [
    "A",
    "B",
    "C",
    "D"
]


# ============================================================
# 8. PREDICTOR ORDER
#
# Keep the same conceptual order used in Methods.
# ============================================================

predictor_order = [

    "Substitution Erosion Rate",

    "Capability Recovery Time",

    "Knowledge Lifetime",

    "Shortcut Evaluation Effort",

    "Innovation Maintenance Load",

    "Knowledge Capacity Gain"
]


predictor_labels = {

    "Substitution Erosion Rate":
        "Substitution Erosion Rate",

    "Capability Recovery Time":
        "Capability Recovery Time",

    "Knowledge Lifetime":
        "Knowledge Lifetime",

    "Shortcut Evaluation Effort":
        "Shortcut Evaluation Effort",

    "Innovation Maintenance Load":
        "Innovation Maintenance Load",

    "Knowledge Capacity Gain":
        "Knowledge Capacity Gain"
}


# ============================================================
# 9. FONT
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
    "Font used:",
    selected_font
)


# ============================================================
# 10. GLOBAL STYLE
# ============================================================

BLACK = "#000000"
GRID = "#D9D9D9"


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
# 11. CREATE FIGURE
# ============================================================

fig, axes = plt.subplots(

    2,

    2,

    figsize=(13.4, 9.0),

    facecolor="white"
)


axes = axes.flatten()


# ============================================================
# 12. Y POSITIONS
# ============================================================

base_y = np.arange(
    len(predictor_order)
)[::-1]


policy_offsets = {

    "Policy_Adaptive_Admission_Control":
        0.16,

    "Policy_Protected_Evaluation":
        0.00,

    "Policy_Additional_Training_Time":
        -0.16
}


# ============================================================
# 13. DRAW FOUR OUTCOME PANELS
# ============================================================

for panel_index, (
    ax,
    target,
    letter
) in enumerate(
    zip(
        axes,
        target_order,
        panel_letters
    )
):

    panel_data = df[
        df["Target"] == target
    ].copy()


    # --------------------------------------------------------
    # Determine symmetric x-axis
    # --------------------------------------------------------

    panel_max = abs(
        panel_data[
            "Standardized Coefficient"
        ]
    ).max()


    x_limit = (
        panel_max
        *
        1.16
    )


    if x_limit == 0:
        x_limit = 1


    ax.set_xlim(
        -x_limit,
        x_limit
    )


    # --------------------------------------------------------
    # Zero line
    # --------------------------------------------------------

    ax.axvline(

        0,

        color=BLACK,

        linewidth=1.0,

        linestyle=(
            0,
            (4, 3)
        ),

        alpha=0.60,

        zorder=1
    )


    # --------------------------------------------------------
    # Horizontal predictor guides
    # --------------------------------------------------------

    for y in base_y:

        ax.axhline(

            y,

            color="#EEEEEE",

            linewidth=0.65,

            zorder=0
        )


    # --------------------------------------------------------
    # Plot each policy
    # --------------------------------------------------------

    for policy in policy_order:

        policy_data = panel_data[
            panel_data["Policy"] == policy
        ]


        for predictor, y in zip(
            predictor_order,
            base_y
        ):

            row = policy_data[
                policy_data["Predictor"]
                ==
                predictor
            ]


            if row.empty:

                raise ValueError(
                    f"Missing row: "
                    f"{policy} / "
                    f"{target} / "
                    f"{predictor}"
                )


            coefficient = float(
                row[
                    "Standardized Coefficient"
                ].iloc[0]
            )


            yy = (
                y
                +
                policy_offsets[
                    policy
                ]
            )


            color = policy_colors[
                policy
            ]


            # ------------------------------------------------
            # Lollipop line from zero to coefficient
            # ------------------------------------------------

            ax.plot(

                [
                    0,
                    coefficient
                ],

                [
                    yy,
                    yy
                ],

                color=color,

                linewidth=1.8,

                alpha=0.62,

                solid_capstyle="round",

                zorder=2
            )


            # ------------------------------------------------
            # Coefficient marker
            # ------------------------------------------------

            ax.scatter(

                coefficient,

                yy,

                s=58,

                marker=
                    policy_markers[
                        policy
                    ],

                facecolor=color,

                edgecolor="white",

                linewidth=0.8,

                zorder=4
            )


    # --------------------------------------------------------
    # Panel title
    # --------------------------------------------------------

    ax.set_title(

        target_titles[
            target
        ],

        fontsize=11.4,

        fontweight="bold",

        pad=11,

        color=BLACK
    )


    # --------------------------------------------------------
    # Panel letter
    # --------------------------------------------------------

    ax.text(

        0.01,

        0.98,

        letter,

        transform=ax.transAxes,

        ha="left",

        va="top",

        fontsize=12,

        fontweight="bold",

        color=BLACK
    )


    # --------------------------------------------------------
    # Predictor labels
    #
    # Only left column gets labels to keep the middle clear.
    # --------------------------------------------------------

    ax.set_yticks(
        base_y
    )


    if letter in [
        "A",
        "C"
    ]:

        ax.set_yticklabels(

            [
                predictor_labels[p]
                for p
                in predictor_order
            ],

            fontsize=8.7
        )


        ax.tick_params(

            axis="y",

            length=0,

            pad=8
        )

    else:

        ax.set_yticklabels(
            []
        )


        ax.tick_params(

            axis="y",

            length=0
        )


    # --------------------------------------------------------
    # X label
    # --------------------------------------------------------

    ax.set_xlabel(

        "Standardized linear regression coefficient",

        fontsize=9.4,

        color=BLACK
    )


    # --------------------------------------------------------
    # X grid
    # --------------------------------------------------------

    ax.grid(

        axis="x",

        color=GRID,

        linewidth=0.65,

        alpha=0.55,

        zorder=0
    )


    # --------------------------------------------------------
    # Remove borders
    # --------------------------------------------------------

    for spine in ax.spines.values():

        spine.set_visible(
            False
        )


    ax.tick_params(

        axis="x",

        labelsize=8.6,

        length=0
    )


# ============================================================
# 14. MAIN TITLE
# ============================================================

fig.suptitle(

    "Standardized Linear Regression Effects Across Policies and Outcomes",

    fontsize=14,

    fontweight="bold",

    y=0.985,

    color=BLACK
)


# ============================================================
# 15. SHARED POLICY LEGEND
# ============================================================

legend_handles = []


for policy in policy_order:

    legend_handles.append(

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
                policy_colors[
                    policy
                ],

            markeredgecolor=
                "white",

            markeredgewidth=
                0.8,

            markersize=
                7.5,

            label=
                policy_labels[
                    policy
                ]
        )
    )


legend = fig.legend(

    handles=
        legend_handles,

    loc=
        "lower center",

    bbox_to_anchor=(
        0.5,
        0.015
    ),

    ncol=3,

    frameon=False,

    fontsize=9,

    columnspacing=2.3
)


for text in legend.get_texts():

    text.set_color(
        BLACK
    )


# ============================================================
# 16. SCIENTIFIC FOOTNOTE
# ============================================================

fig.text(

    0.5,

    0.067,

    (
        "Positive coefficients indicate that higher predictor values are "
        "associated with larger policy improvement; negative coefficients "
        "indicate smaller policy improvement. Predictors are standardized "
        "by their Development-set standard deviation; outcome units remain "
        "outcome-specific."
    ),

    ha="center",

    va="center",

    fontsize=8.1,

    color=BLACK
)


# ============================================================
# 17. LAYOUT
# ============================================================

plt.subplots_adjust(

    left=0.225,

    right=0.985,

    top=0.91,

    bottom=0.155,

    wspace=0.22,

    hspace=0.32
)


# ============================================================
# 18. CENTRAL "+" SEPARATORS
# ============================================================

pos_A = axes[0].get_position()
pos_B = axes[1].get_position()
pos_C = axes[2].get_position()
pos_D = axes[3].get_position()


# ------------------------------------------------------------
# Vertical separator
# ------------------------------------------------------------

vertical_x = (
    pos_A.x1
    +
    pos_B.x0
) / 2


vertical_bottom = min(
    pos_C.y0,
    pos_D.y0
)


vertical_top = max(
    pos_A.y1,
    pos_B.y1
)


fig.add_artist(

    Line2D(

        [
            vertical_x,
            vertical_x
        ],

        [
            vertical_bottom,
            vertical_top
        ],

        transform=
            fig.transFigure,

        color=
            BLACK,

        linewidth=
            1.0,

        alpha=
            0.25,

        zorder=
            20
    )
)


# ------------------------------------------------------------
# Horizontal separator
# ------------------------------------------------------------

horizontal_y = (
    pos_A.y0
    +
    pos_C.y1
) / 2


horizontal_left = min(
    pos_A.x0,
    pos_C.x0
)


horizontal_right = max(
    pos_B.x1,
    pos_D.x1
)


fig.add_artist(

    Line2D(

        [
            horizontal_left,
            horizontal_right
        ],

        [
            horizontal_y,
            horizontal_y
        ],

        transform=
            fig.transFigure,

        color=
            BLACK,

        linewidth=
            1.0,

        alpha=
            0.25,

        zorder=
            20
    )
)


# ============================================================
# 19. SAVE MAIN FIGURE
# ============================================================

png_path = (
    base_dir
    /
    "Figure_Standardized_Linear_Effects_2x2.png"
)

pdf_path = (
    base_dir
    /
    "Figure_Standardized_Linear_Effects_2x2.pdf"
)

svg_path = (
    base_dir
    /
    "Figure_Standardized_Linear_Effects_2x2.svg"
)


fig.savefig(

    png_path,

    dpi=1000,

    bbox_inches="tight",

    facecolor="white"
)


fig.savefig(

    pdf_path,

    bbox_inches="tight",

    facecolor="white"
)


fig.savefig(

    svg_path,

    bbox_inches="tight",

    facecolor="white"
)


plt.show()


# ============================================================
# 20. CREATE DOMINANT-PREDICTOR AUDIT FILE
# ============================================================

dominant = (

    df
    .sort_values(
        [
            "Policy",
            "Target",
            "Absolute Rank Within Problem"
        ]
    )
    .groupby(
        [
            "Policy",
            "Target"
        ],
        as_index=False
    )
    .first()
)


dominant_output = (
    base_dir
    /
    "Dominant_Predictors_Summary.csv"
)


dominant[
    [
        "Policy",
        "Target",
        "Predictor",
        "Standardized Coefficient",
        "Direction"
    ]
].to_csv(

    dominant_output,

    index=False
)


# ============================================================
# 21. PRINT DOMINANT PREDICTORS
# ============================================================

print(
    "\n======================================"
)

print(
    "DOMINANT PREDICTORS"
)

print(
    "======================================"
)


print(

    dominant[
        [
            "Policy",
            "Target",
            "Predictor",
            "Standardized Coefficient",
            "Direction"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# 22. FINAL OUTPUT
# ============================================================

print(
    "\n======================================"
)

print(
    "INTERPRETABLE ML FIGURE COMPLETED"
)

print(
    "======================================"
)


print(
    "\nPNG:"
)

print(
    png_path
)


print(
    "\nPDF:"
)

print(
    pdf_path
)


print(
    "\nSVG:"
)

print(
    svg_path
)


print(
    "\nDominant predictor audit:"
)

print(
    dominant_output
)