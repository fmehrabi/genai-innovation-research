# ============================================================
# EXTERNAL VALIDATION
# 1) Compact main table
# 2) Main R² figure
# 3) Supplementary 4×3 predicted-vs-actual figure
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from matplotlib import font_manager
from matplotlib.lines import Line2D
from pathlib import Path


# ============================================================
# 1. WORKING DIRECTORY
# ============================================================

base_dir = Path(__file__).resolve().parent


# ============================================================
# 2. FIND INPUT FILES AUTOMATICALLY
# ============================================================

performance_files = list(
    base_dir.glob("External_Model_Performance*.csv")
)

prediction_files = list(
    base_dir.glob("External_Predictions_vs_Actual*.csv")
)


if len(performance_files) == 0:
    raise FileNotFoundError(
        "External_Model_Performance.csv was not found."
    )

if len(prediction_files) == 0:
    raise FileNotFoundError(
        "External_Predictions_vs_Actual.csv was not found."
    )


performance_path = performance_files[0]
prediction_path = prediction_files[0]


print("\nPerformance file:")
print(performance_path.name)

print("\nPrediction file:")
print(prediction_path.name)


# ============================================================
# 3. READ DATA
# ============================================================

perf = pd.read_csv(performance_path)

pred = pd.read_csv(prediction_path)


print("\nPerformance rows:", len(perf))
print("Prediction rows:", len(pred))


# ============================================================
# 4. REQUIRED COLUMNS
# ============================================================

required_perf = [
    "Policy",
    "Target",
    "Model",
    "External N",
    "MAE",
    "RMSE",
    "R2",
    "Median Absolute Error"
]


required_pred = [
    "Policy",
    "Target",
    "Actual External Improvement",
    "Linear Prediction Before Simulation",
    "Tree Prediction Before Simulation"
]


for col in required_perf:
    if col not in perf.columns:
        raise ValueError(
            f"Missing column in performance file: {col}"
        )


for col in required_pred:
    if col not in pred.columns:
        raise ValueError(
            f"Missing column in prediction file: {col}"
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


print("\nFont:", selected_font)


# ============================================================
# 6. GLOBAL STYLE
# ============================================================

BLACK = "#000000"

LINEAR_COLOR = "#F2A7A0"   # pastel peach
TREE_COLOR = "#8FC9B5"     # pastel mint

LINEAR_EDGE = "#D98279"
TREE_EDGE = "#64A68E"


plt.rcParams.update({

    "font.family": selected_font,

    "text.color": BLACK,

    "axes.labelcolor": BLACK,

    "axes.titlecolor": BLACK,

    "xtick.color": BLACK,

    "ytick.color": BLACK,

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
# PART A
# CREATE COMPACT MAIN TABLE
# ============================================================

table_rows = []


for policy in policy_order:

    for target in target_order:

        subset = perf[
            (perf["Policy"] == policy)
            &
            (perf["Target"] == target)
        ]


        linear = subset[
            subset["Model"] == "Linear Regression"
        ].iloc[0]


        tree = subset[
            subset["Model"] == "Regression Tree"
        ].iloc[0]


        table_rows.append({

            "Policy":
                policy_titles[policy],

            "Outcome":
                target_labels[target],

            "External N":
                int(linear["External N"]),

            "Linear MAE":
                linear["MAE"],

            "Linear RMSE":
                linear["RMSE"],

            "Linear R2":
                linear["R2"],

            "Tree MAE":
                tree["MAE"],

            "Tree RMSE":
                tree["RMSE"],

            "Tree R2":
                tree["R2"]
        })


table = pd.DataFrame(
    table_rows
)


table_output = (
    base_dir /
    "Table_External_Validation_Performance_Compact.csv"
)


table.to_csv(
    table_output,
    index=False
)


print("\nCompact table created:")
print(table_output)


# ============================================================
# PART B
# MAIN FIGURE — EXTERNAL R²
# ============================================================

fig, axes = plt.subplots(

    1,

    3,

    figsize=(13.0, 4.3),

    sharex=True,

    sharey=True
)


fig.patch.set_facecolor(
    "white"
)


y_offsets = {

    "Linear Regression": -0.10,

    "Regression Tree": 0.10
}


model_colors = {

    "Linear Regression":
        LINEAR_COLOR,

    "Regression Tree":
        TREE_COLOR
}


model_markers = {

    "Linear Regression": "s",

    "Regression Tree": "D"
}


for panel_index, (
    ax,
    policy,
    letter
) in enumerate(
    zip(
        axes,
        policy_order,
        panel_letters
    )
):

    pdata = perf[
        perf["Policy"] == policy
    ]


    # --------------------------------------------------------
    # Horizontal guides
    # --------------------------------------------------------

    for i in range(
        len(target_order)
    ):

        ax.axhline(

            i,

            color="#EAEAEA",

            linewidth=0.75,

            zorder=0
        )


    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    for model in [
        "Linear Regression",
        "Regression Tree"
    ]:

        xs = []
        ys = []


        for i, target in enumerate(
            target_order
        ):

            row = pdata[
                (pdata["Target"] == target)
                &
                (pdata["Model"] == model)
            ]


            value = float(
                row["R2"].iloc[0]
            )


            xs.append(
                value
            )


            ys.append(
                i
                +
                y_offsets[model]
            )


        ax.scatter(

            xs,

            ys,

            s=74,

            marker=
                model_markers[model],

            color=
                model_colors[model],

            edgecolor="white",

            linewidth=1.0,

            label=model,

            zorder=5
        )


        # ----------------------------------------------------
        # Numeric R² labels
        # ----------------------------------------------------

        for x, y in zip(
            xs,
            ys
        ):

            if model == "Regression Tree":

                label_x = x - 0.022
                ha = "right"

            else:

                label_x = x + 0.022
                ha = "left"


            ax.text(

                label_x,

                y,

                f"{x:.2f}",

                ha=ha,

                va="center",

                fontsize=8.5,

                color=BLACK,

                fontweight="medium",

                zorder=6
            )


    # --------------------------------------------------------
    # Grid
    # --------------------------------------------------------

    ax.grid(

        axis="x",

        color="#EAEAEA",

        linewidth=0.7
    )


    # --------------------------------------------------------
    # Panel title
    # --------------------------------------------------------

    ax.set_title(

        f"({letter})  "
        f"{policy_titles[policy]}",

        loc="left",

        fontsize=10.5,

        fontweight="semibold",

        color=BLACK,

        pad=11
    )


    # --------------------------------------------------------
    # Y labels
    # --------------------------------------------------------

    ax.set_yticks(
        range(
            len(target_order)
        )
    )


    if panel_index == 0:

        ax.set_yticklabels(

            [
                target_labels[t]
                for t in target_order
            ],

            fontsize=9.1,

            color=BLACK
        )

    else:

        ax.tick_params(

            axis="y",

            labelleft=False
        )


    ax.invert_yaxis()


    # --------------------------------------------------------
    # X axis
    # --------------------------------------------------------

    ax.set_xlim(
        0.50,
        0.95
    )


    ax.set_xticks([
        0.5,
        0.6,
        0.7,
        0.8,
        0.9
    ])


    ax.tick_params(

        axis="x",

        labelsize=8.8,

        colors=BLACK,

        length=0
    )


    ax.tick_params(

        axis="y",

        colors=BLACK,

        length=0,

        pad=8
    )


    # --------------------------------------------------------
    # Remove borders
    # --------------------------------------------------------

    for spine in ax.spines.values():

        spine.set_visible(
            False
        )


# ============================================================
# COMMON X LABEL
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
# SHARED LEGEND
# ============================================================

handles, labels = (
    axes[0]
    .get_legend_handles_labels()
)


legend = fig.legend(

    handles,

    labels,

    loc="lower center",

    bbox_to_anchor=(
        0.60,
        0.005
    ),

    ncol=2,

    frameon=False,

    columnspacing=2.5,

    fontsize=9.2
)


for text in legend.get_texts():

    text.set_color(
        BLACK
    )


# ============================================================
# LAYOUT
# ============================================================

plt.subplots_adjust(

    left=0.255,

    right=0.985,

    top=0.87,

    bottom=0.24,

    wspace=0.11
)


# ============================================================
# PANEL SEPARATORS
# ============================================================

pos_A = axes[0].get_position()
pos_B = axes[1].get_position()
pos_C = axes[2].get_position()


separator_AB = (
    pos_A.x1
    +
    pos_B.x0
) / 2


separator_BC = (
    pos_B.x1
    +
    pos_C.x0
) / 2


separator_bottom = (
    pos_A.y0
    -
    0.015
)


separator_top = (
    pos_A.y1
    +
    0.035
)


for separator in [
    separator_AB,
    separator_BC
]:

    fig.add_artist(

        Line2D(

            [
                separator,
                separator
            ],

            [
                separator_bottom,
                separator_top
            ],

            transform=
                fig.transFigure,

            color=BLACK,

            linewidth=0.8,

            alpha=0.30,

            zorder=10
        )
    )


# ============================================================
# SAVE MAIN FIGURE
# ============================================================

main_png = (
    base_dir /
    "External_Validation_R2_Compact.png"
)

main_pdf = (
    base_dir /
    "External_Validation_R2_Compact.pdf"
)

main_svg = (
    base_dir /
    "External_Validation_R2_Compact.svg"
)


plt.savefig(

    main_png,

    dpi=1200,

    bbox_inches="tight",

    facecolor="white"
)


plt.savefig(

    main_pdf,

    bbox_inches="tight",

    facecolor="white"
)


plt.savefig(

    main_svg,

    bbox_inches="tight",

    facecolor="white"
)


plt.show()


# ============================================================
# PART C
# SUPPLEMENTARY FIGURE 4 × 3
# PREDICTED VS ACTUAL
# ============================================================

fig, axes = plt.subplots(

    4,

    3,

    figsize=(12.3, 13.2),

    facecolor="white"
)


letters = list(
    "ABCDEFGHIJKL"
)


letter_index = 0


# ============================================================
# LOOP THROUGH POLICY × OUTCOME
# ============================================================

for row_index, target in enumerate(
    target_order
):

    for col_index, policy in enumerate(
        policy_order
    ):

        ax = axes[
            row_index,
            col_index
        ]


        subset = pred[
            (pred["Policy"] == policy)
            &
            (pred["Target"] == target)
        ]


        actual = subset[
            "Actual External Improvement"
        ].to_numpy(
            dtype=float
        )


        linear = subset[
            "Linear Prediction Before Simulation"
        ].to_numpy(
            dtype=float
        )


        tree = subset[
            "Tree Prediction Before Simulation"
        ].to_numpy(
            dtype=float
        )


        # ----------------------------------------------------
        # Calculate R² directly
        # ----------------------------------------------------

        def r2_score_manual(
            actual_values,
            predicted_values
        ):

            ss_res = np.sum(

                (
                    actual_values
                    -
                    predicted_values
                ) ** 2
            )


            ss_tot = np.sum(

                (
                    actual_values
                    -
                    np.mean(
                        actual_values
                    )
                ) ** 2
            )


            return (
                1
                -
                ss_res
                /
                ss_tot
            )


        linear_r2 = r2_score_manual(
            actual,
            linear
        )


        tree_r2 = r2_score_manual(
            actual,
            tree
        )


        # ----------------------------------------------------
        # Common range
        # ----------------------------------------------------

        values = np.concatenate([
            actual,
            linear,
            tree
        ])


        vmin = np.nanmin(
            values
        )


        vmax = np.nanmax(
            values
        )


        vrange = vmax - vmin


        if vrange == 0:
            vrange = 1


        pad = (
            0.07
            *
            vrange
        )


        low = (
            vmin
            -
            pad
        )


        high = (
            vmax
            +
            pad
        )


        # ----------------------------------------------------
        # Linear scatter
        # ----------------------------------------------------

        ax.scatter(

            actual,

            linear,

            s=18,

            marker="o",

            facecolor=
                LINEAR_COLOR,

            edgecolor=
                LINEAR_EDGE,

            linewidth=0.25,

            alpha=0.60,

            zorder=3
        )


        # ----------------------------------------------------
        # Tree scatter
        # ----------------------------------------------------

        ax.scatter(

            actual,

            tree,

            s=19,

            marker="s",

            facecolor=
                TREE_COLOR,

            edgecolor=
                TREE_EDGE,

            linewidth=0.25,

            alpha=0.58,

            zorder=3
        )


        # ----------------------------------------------------
        # 1:1 line
        # ----------------------------------------------------

        ax.plot(

            [
                low,
                high
            ],

            [
                low,
                high
            ],

            color=BLACK,

            linewidth=0.9,

            linestyle=(
                0,
                (4, 3)
            ),

            alpha=0.65,

            zorder=2
        )


        ax.set_xlim(
            low,
            high
        )


        ax.set_ylim(
            low,
            high
        )


        ax.set_box_aspect(
            1
        )


        # ----------------------------------------------------
        # R² annotation
        # ----------------------------------------------------

        ax.text(

            0.04,

            0.96,

            (
                f"Linear R² = "
                f"{linear_r2:.2f}\n"

                f"Tree R² = "
                f"{tree_r2:.2f}"
            ),

            transform=
                ax.transAxes,

            ha="left",

            va="top",

            fontsize=7.7,

            color=BLACK,

            bbox=dict(

                boxstyle=
                    "round,pad=0.20",

                facecolor="white",

                edgecolor="none",

                alpha=0.82
            ),

            zorder=5
        )


        # ----------------------------------------------------
        # Panel letter
        # ----------------------------------------------------

        ax.text(

            0.96,

            0.04,

            letters[
                letter_index
            ],

            transform=
                ax.transAxes,

            ha="right",

            va="bottom",

            fontsize=9,

            fontweight="bold",

            color=BLACK
        )


        letter_index += 1


        # ----------------------------------------------------
        # Policy title top row
        # ----------------------------------------------------

        if row_index == 0:

            ax.set_title(

                policy_titles[
                    policy
                ],

                fontsize=10.3,

                fontweight="semibold",

                color=BLACK,

                pad=11
            )


        # ----------------------------------------------------
        # Grid
        # ----------------------------------------------------

        ax.grid(

            color="#EAEAEA",

            linewidth=0.60
        )


        for spine in ax.spines.values():

            spine.set_visible(
                False
            )


        ax.tick_params(

            axis="both",

            colors=BLACK,

            labelsize=7.5,

            length=2.5
        )


# ============================================================
# COMMON AXIS LABELS
# ============================================================

fig.supxlabel(

    "Actual external policy effect",

    x=0.595,

    y=0.073,

    fontsize=10.3,

    fontweight="medium",

    color=BLACK
)


fig.supylabel(

    "Predicted policy effect",

    x=0.055,

    y=0.535,

    fontsize=10.3,

    fontweight="medium",

    color=BLACK
)


# ============================================================
# LAYOUT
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
# ROW LABELS
# ============================================================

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

        fontsize=8.5,

        fontweight="semibold",

        color=BLACK
    )


# ============================================================
# LEGEND
# ============================================================

legend_handles = [

    Line2D(

        [0],

        [0],

        marker="o",

        linestyle="None",

        markerfacecolor=
            LINEAR_COLOR,

        markeredgecolor=
            LINEAR_EDGE,

        markersize=7,

        label=
            "Linear Regression"
    ),

    Line2D(

        [0],

        [0],

        marker="s",

        linestyle="None",

        markerfacecolor=
            TREE_COLOR,

        markeredgecolor=
            TREE_EDGE,

        markersize=7,

        label=
            "Regression Tree"
    ),

    Line2D(

        [0, 1],

        [0, 1],

        color=BLACK,

        linestyle=(0, (4, 3)),

        linewidth=0.9,

        label=
            "1:1 Reference"
    )
]


legend = fig.legend(

    handles=
        legend_handles,

    loc=
        "lower center",

    bbox_to_anchor=(
        0.595,
        0.018
    ),

    ncol=3,

    frameon=False,

    fontsize=9,

    columnspacing=2.1
)


for text in legend.get_texts():

    text.set_color(
        BLACK
    )


# ============================================================
# SAVE SUPPLEMENTARY FIGURE
# ============================================================

supp_png = (
    base_dir /
    "Supplementary_External_Predicted_vs_Actual_4x3.png"
)

supp_pdf = (
    base_dir /
    "Supplementary_External_Predicted_vs_Actual_4x3.pdf"
)

supp_svg = (
    base_dir /
    "Supplementary_External_Predicted_vs_Actual_4x3.svg"
)


plt.savefig(

    supp_png,

    dpi=600,

    bbox_inches="tight",

    facecolor="white"
)


plt.savefig(

    supp_pdf,

    bbox_inches="tight",

    facecolor="white"
)


plt.savefig(

    supp_svg,

    bbox_inches="tight",

    facecolor="white"
)


plt.show()


# ============================================================
# FINISHED
# ============================================================

print("\n====================================")
print("ALL EXTERNAL VALIDATION OUTPUTS DONE")
print("====================================")


print("\nTable:")
print(table_output)


print("\nMain Figure:")
print(main_png)


print("\nSupplementary Figure:")
print(supp_png)