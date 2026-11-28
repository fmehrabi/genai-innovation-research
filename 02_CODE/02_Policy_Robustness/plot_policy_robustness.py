# ============================================================
# 5.2 POLICY ROBUSTNESS UNDER PARAMETER UNCERTAINTY
#
# Main Figure:
# Distribution of Paired Policy Effects under Parameter Uncertainty
#
# Source:
# Policy_Robustness_Summary.csv
#
# Primary analysis:
# First independent uncertainty sample A (n = 512)
# ============================================================

from pathlib import Path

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
        "Policy_Robustness_Summary*.csv"
    )
)

if len(files) == 0:
    raise FileNotFoundError(
        "Policy_Robustness_Summary.csv was not found."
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

print(
    "\nRows in file:",
    len(df)
)


# ============================================================
# 4. USE PRIMARY INDEPENDENT SAMPLE ONLY
# ============================================================

data = df[
    df["Subset"] == "A_512"
].copy()

print(
    "Rows used for primary figure:",
    len(data)
)


# ============================================================
# 5. POLICY ORDER AND LABELS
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
# 6. OUTCOME ORDER AND LABELS
# ============================================================

metric_order = [
    "Unresolved Candidate Pool - Time Average",
    "Human Cognitive Evaluation Capability - Month 60",
    "Validated Organizational Knowledge Base - Month 60",
    "Active Innovation Portfolio - Month 60"
]

metric_titles = {
    "Unresolved Candidate Pool - Time Average":
        "Unresolved Candidate Pool",

    "Human Cognitive Evaluation Capability - Month 60":
        "Human Cognitive Evaluation Capability",

    "Validated Organizational Knowledge Base - Month 60":
        "Validated Organizational Knowledge Base",

    "Active Innovation Portfolio - Month 60":
        "Active Innovation Portfolio"
}

panel_letters = [
    "A",
    "B",
    "C",
    "D"
]


# ============================================================
# 7. COLORS
# ============================================================

POLICY_COLORS = {
    "Policy_Adaptive_Admission_Control":
        "#E754A6",

    "Policy_Protected_Evaluation":
        "#E76F51",

    "Policy_Additional_Training_Time":
        "#66A9FF"
}

BLACK = "#000000"
GRID = "#D9D9D9"


# ============================================================
# 8. FONT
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
# 9. GLOBAL STYLE
# ============================================================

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
# 10. CREATE 2 × 2 FIGURE
# ============================================================

fig, axes = plt.subplots(

    2,

    2,

    figsize=(13.2, 8.7),

    facecolor="white"
)

axes = axes.flatten()


# ============================================================
# 11. Y POSITIONS
# ============================================================

y_positions = {
    "Policy_Adaptive_Admission_Control":
        2,

    "Policy_Protected_Evaluation":
        1,

    "Policy_Additional_Training_Time":
        0
}


# ============================================================
# 12. DRAW PANELS
# ============================================================

for ax, metric, letter in zip(
    axes,
    metric_order,
    panel_letters
):

    panel_data = data[
        data["Metric"] == metric
    ]


    # --------------------------------------------------------
    # Zero reference
    # --------------------------------------------------------

    ax.axvline(

        x=0,

        color=BLACK,

        linewidth=1.0,

        linestyle=(0, (4, 3)),

        alpha=0.65,

        zorder=1
    )


    # --------------------------------------------------------
    # Policy intervals
    # --------------------------------------------------------

    for policy in policy_order:

        row = panel_data[
            panel_data["Policy"] == policy
        ].iloc[0]


        median = float(
            row["Median Improvement"]
        )

        p05 = float(
            row["P05 Improvement"]
        )

        p25 = float(
            row["P25 Improvement"]
        )

        p75 = float(
            row["P75 Improvement"]
        )

        p95 = float(
            row["P95 Improvement"]
        )

        y = y_positions[
            policy
        ]

        color = POLICY_COLORS[
            policy
        ]


        # ----------------------------------------------------
        # P05–P95
        # ----------------------------------------------------

        ax.plot(

            [p05, p95],

            [y, y],

            color=color,

            linewidth=2.0,

            alpha=0.55,

            solid_capstyle="round",

            zorder=2
        )


        # ----------------------------------------------------
        # P25–P75
        # ----------------------------------------------------

        ax.plot(

            [p25, p75],

            [y, y],

            color=color,

            linewidth=7.0,

            alpha=0.90,

            solid_capstyle="round",

            zorder=3
        )


        # ----------------------------------------------------
        # Median
        # ----------------------------------------------------

        ax.scatter(

            median,

            y,

            s=72,

            marker="o",

            facecolor=color,

            edgecolor="white",

            linewidth=1.0,

            zorder=4
        )


        # ----------------------------------------------------
        # Median label
        # ----------------------------------------------------

        x_range = (
            panel_data["P95 Improvement"].max()
            -
            panel_data["P05 Improvement"].min()
        )

        if x_range == 0:
            x_range = 1

        offset = (
            0.018
            *
            x_range
        )


        if median >= 0:

            label_x = (
                median
                +
                offset
            )

            ha = "left"

        else:

            label_x = (
                median
                -
                offset
            )

            ha = "right"


        ax.text(

            label_x,

            y,

            f"{median:.2f}",

            ha=ha,

            va="center",

            fontsize=8.6,

            color=BLACK,

            zorder=5
        )


    # --------------------------------------------------------
    # Panel title
    # --------------------------------------------------------

    ax.set_title(

        metric_titles[
            metric
        ],

        fontsize=11.5,

        fontweight="bold",

        pad=10,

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
    # Y labels
    # Only shown in left-column panels A and C
    # --------------------------------------------------------

    ax.set_yticks(
        [2, 1, 0]
    )

    if letter in ["A", "C"]:

        ax.set_yticklabels(
            [
                "Adaptive Admission\nControl",
                "Protected\nEvaluation",
                "Additional Training\nTime"
            ],
            fontsize=8.8
        )

        ax.tick_params(
            axis="y",
            length=0,
            pad=7
        )

    else:

        ax.set_yticklabels([])

        ax.tick_params(
            axis="y",
            length=0
        )


    # --------------------------------------------------------
    # X label
    # --------------------------------------------------------

    ax.set_xlabel(

        "Paired absolute policy effect",

        fontsize=9.7,

        color=BLACK
    )


    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    ax.grid(

        axis="x",

        color=GRID,

        linewidth=0.7,

        alpha=0.55,

        zorder=0
    )


    # --------------------------------------------------------
    # Remove panel borders
    # --------------------------------------------------------

    for spine in ax.spines.values():

        spine.set_visible(
            False
        )


    ax.tick_params(

        axis="x",

        labelsize=8.8,

        length=0
    )


# ============================================================
# 13. MAIN TITLE
# ============================================================

fig.suptitle(

    "Distribution of Paired Policy Effects under Parameter Uncertainty",

    fontsize=14,

    fontweight="bold",

    y=0.985,

    color=BLACK
)


# ============================================================
# 14. LEGEND
# ============================================================

legend_handles = [

    Line2D(
        [0, 1],
        [0, 0],
        color="#6B7280",
        linewidth=2.0,
        alpha=0.55,
        label="P05–P95"
    ),

    Line2D(
        [0, 1],
        [0, 0],
        color="#6B7280",
        linewidth=7.0,
        alpha=0.90,
        label="P25–P75"
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="None",
        markerfacecolor="#6B7280",
        markeredgecolor="white",
        markersize=8,
        label="Median"
    ),

    Line2D(
        [0, 1],
        [0, 0],
        color=BLACK,
        linewidth=1.0,
        linestyle=(0, (4, 3)),
        label="No policy effect"
    )
]


legend = fig.legend(

    handles=legend_handles,

    loc="lower center",

    bbox_to_anchor=(0.5, 0.01),

    ncol=4,

    frameon=False,

    fontsize=9,

    columnspacing=2.2
)


for text in legend.get_texts():

    text.set_color(
        BLACK
    )


# ============================================================
# 15. FOOTNOTE
# ============================================================

fig.text(

    0.5,

    0.065,

    (
        "Positive values indicate change in the preferred direction. "
        "Results are based on the first independent uncertainty sample "
        "(A; n = 512)."
    ),

    ha="center",

    va="center",

    fontsize=8.5,

    color=BLACK
)


# ============================================================
# 16. LAYOUT
# ============================================================

plt.subplots_adjust(

    left=0.19,

    right=0.985,

    top=0.91,

    bottom=0.15,

    wspace=0.25,

    hspace=0.34
)


# ============================================================
# 17. CENTRAL "+" SEPARATORS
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

        transform=fig.transFigure,

        color=BLACK,

        linewidth=1.0,

        alpha=0.28,

        zorder=20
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

        transform=fig.transFigure,

        color=BLACK,

        linewidth=1.0,

        alpha=0.28,

        zorder=20
    )
)


# ============================================================
# 18. SAVE OUTPUTS
# ============================================================

png_path = (
    base_dir
    /
    "Figure_Policy_Robustness_2x2_Final.png"
)

pdf_path = (
    base_dir
    /
    "Figure_Policy_Robustness_2x2_Final.pdf"
)

svg_path = (
    base_dir
    /
    "Figure_Policy_Robustness_2x2_Final.svg"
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
# 19. FINAL MESSAGE
# ============================================================

print(
    "\n======================================"
)

print(
    "POLICY ROBUSTNESS FIGURE COMPLETED"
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