#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 3 — Publication Figures and Tables
----------------------------------------
Purpose:
Create publication-ready figures and tables from the already frozen Phase 3 outputs.

Scientific protection:
- No model is trained.
- No model is retuned.
- No rule is edited.
- No prediction is regenerated.
- No source file inside 09_FINAL is modified.
- All outputs are derived only from frozen comma-separated-value and JSON files.

Terminology rule:
- Visible labels use full names.
- The only allowed symbol-plus-name form is:
  R² (Coefficient of Determination)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ======================================================================
# Paths
# ======================================================================

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "09_FINAL"

OUTPUT = ROOT / "12_PUBLICATION_FIGURES_AND_TABLES"
MAIN_FIGURES = OUTPUT / "01_Main_Figures"
SUPPLEMENTARY_FIGURES = OUTPUT / "02_Supplementary_Figures"
MAIN_TABLES = OUTPUT / "03_Main_Tables"
SUPPLEMENTARY_TABLES = OUTPUT / "04_Supplementary_Tables"
QUALITY_CONTROL = OUTPUT / "05_Quality_Control"

for folder in [
    OUTPUT,
    MAIN_FIGURES,
    SUPPLEMENTARY_FIGURES,
    MAIN_TABLES,
    SUPPLEMENTARY_TABLES,
    QUALITY_CONTROL,
]:
    folder.mkdir(parents=True, exist_ok=True)

def first_existing_source(*candidates: Path) -> Path:
    """
    Return the first existing path from the ordered candidate list.
    This is used only to accommodate the final-package layout, not to
    substitute older analytical results.
    """
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


SOURCES = {
    "Internal model performance":
        FINAL / "01_Core_Evidence" / "Model_Performance_Comparison.csv",
    "Linear effect summary":
        FINAL / "03_Models_and_Interpretation" / "Linear_Effect_Summary.csv",
    "Conditional tree rules":
        FINAL / "03_Models_and_Interpretation" / "Tree_Conditional_Rules.csv",

    # In the current authoritative Phase 3 master package this file is
    # intentionally stored under 01_Core_Evidence. The second candidate is
    # retained only for compatibility with an earlier packaging layout.
    "External model performance":
        first_existing_source(
            FINAL / "01_Core_Evidence" / "External_Model_Performance.csv",
            FINAL / "04_External_Validation" / "External_Model_Performance.csv",
        ),

    "External predictions versus actual values":
        FINAL / "04_External_Validation" / "External_Predictions_vs_Actual.csv",
    "External conditional rule validation":
        FINAL / "04_External_Validation" / "External_Rule_Validation.csv",
    "Global sensitivity indices":
        FINAL / "05_Synthesis" / "Sensitivity_Indices_128_256_512.csv",
    "External validation quality control":
        FINAL / "02_QC" / "Stage_3F_Validation_Checks.json",
}

missing_sources = [f"{name}: {path}" for name, path in SOURCES.items() if not path.exists()]
if missing_sources:
    raise FileNotFoundError(
        "Required frozen source files are missing:\n" + "\n".join(missing_sources)
    )

print("=" * 78)
print("PHASE 3 PUBLICATION OUTPUT PRE-FLIGHT")
print("=" * 78)
print("Authoritative frozen source package: 09_FINAL")
for source_name, source_path in SOURCES.items():
    print(f"FOUND: {source_name} -> {source_path.relative_to(ROOT)}")
print("")


# ======================================================================
# Display mappings — no abbreviations in created outputs
# ======================================================================

POLICY_MAP = {
    "Policy_Adaptive_Admission_Control": "Adaptive Admission Control",
    "Adaptive Admission Control": "Adaptive Admission Control",
    "Adaptive": "Adaptive Admission Control",

    "Policy_Protected_Evaluation": "Protected Evaluation",
    "Protected Evaluation": "Protected Evaluation",
    "Protected": "Protected Evaluation",

    "Policy_Additional_Training_Time": "Additional Training Time",
    "Additional Training Time": "Additional Training Time",
    "Additional": "Additional Training Time",
}

TARGET_MAP = {
    "Target | UCP Time Average Improvement":
        "Unresolved Candidate Pool Time-Average Improvement",
    "UCP Time Average Improvement":
        "Unresolved Candidate Pool Time-Average Improvement",
    "Unresolved Candidate Pool - Time Average":
        "Unresolved Candidate Pool Time-Average Improvement",
    "Unresolved Candidate Pool Time Average":
        "Unresolved Candidate Pool Time-Average Improvement",

    "Target | HCEC Month 60 Improvement":
        "Human Cognitive Evaluation Capability at Month 60 Improvement",
    "HCEC Month 60 Improvement":
        "Human Cognitive Evaluation Capability at Month 60 Improvement",
    "Human Cognitive Evaluation Capability - Month 60":
        "Human Cognitive Evaluation Capability at Month 60 Improvement",

    "Target | VOKB Month 60 Improvement":
        "Validated Organizational Knowledge Base at Month 60 Improvement",
    "VOKB Month 60 Improvement":
        "Validated Organizational Knowledge Base at Month 60 Improvement",
    "Validated Organizational Knowledge Base - Month 60":
        "Validated Organizational Knowledge Base at Month 60 Improvement",

    "Target | AIP Month 60 Improvement":
        "Active Innovation Portfolio at Month 60 Improvement",
    "AIP Month 60 Improvement":
        "Active Innovation Portfolio at Month 60 Improvement",
    "Active Innovation Portfolio - Month 60":
        "Active Innovation Portfolio at Month 60 Improvement",
}

OUTCOME_MAP = {
    "Unresolved Candidate Pool": "Unresolved Candidate Pool",
    "Human Cognitive Evaluation Capability": "Human Cognitive Evaluation Capability",
    "Validated Organizational Knowledge Base": "Validated Organizational Knowledge Base",
    "Active Innovation Portfolio": "Active Innovation Portfolio",
}

MODEL_MAP = {
    "Median Benchmark": "Median Benchmark",
    "Linear Regression": "Linear Regression",
    "Regression Tree": "Regression Tree",
    "Linear": "Linear Regression",
    "Tree": "Regression Tree",
}


def display_policy(value) -> str:
    text = str(value)
    return POLICY_MAP.get(text, text.replace("_", " "))


def display_target(value) -> str:
    text = str(value)
    if text in TARGET_MAP:
        return TARGET_MAP[text]

    replacements = {
        "UCP": "Unresolved Candidate Pool",
        "HCEC": "Human Cognitive Evaluation Capability",
        "VOKB": "Validated Organizational Knowledge Base",
        "AIP": "Active Innovation Portfolio",
        "Month 60": "at Month 60",
        "Time Average": "Time-Average",
        "Target | ": "",
        "_": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


def display_outcome(value) -> str:
    text = str(value)
    if text in OUTCOME_MAP:
        return OUTCOME_MAP[text]
    return display_target(text).replace(" Improvement", "")


def display_model(value) -> str:
    text = str(value)
    return MODEL_MAP.get(text, text.replace("_", " "))


def problem_label(policy, target) -> str:
    return f"{display_policy(policy)} — {display_target(target)}"


def normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def find_column(
    dataframe: pd.DataFrame,
    exact_candidates: list[str] | None = None,
    required_terms: list[str] | None = None,
    forbidden_terms: list[str] | None = None,
) -> str:
    exact_candidates = exact_candidates or []
    required_terms = required_terms or []
    forbidden_terms = forbidden_terms or []

    normalized_columns = {normalized(column): column for column in dataframe.columns}

    for candidate in exact_candidates:
        key = normalized(candidate)
        if key in normalized_columns:
            return normalized_columns[key]

    matches = []
    for column in dataframe.columns:
        key = normalized(column)
        if all(normalized(term) in key for term in required_terms) and not any(
            normalized(term) in key for term in forbidden_terms
        ):
            matches.append(column)

    if len(matches) == 1:
        return matches[0]

    raise KeyError(
        "Could not uniquely identify a required column.\n"
        f"Exact candidates: {exact_candidates}\n"
        f"Required terms: {required_terms}\n"
        f"Forbidden terms: {forbidden_terms}\n"
        f"Available columns: {list(dataframe.columns)}"
    )


def save_dataframe(dataframe: pd.DataFrame, path: Path) -> None:
    dataframe.to_csv(path, index=False, encoding="utf-8-sig")


def save_figure(fig, stem: Path) -> list[Path]:
    outputs = []
    for extension, options in [
        (".png", {"dpi": 600}),
        (".pdf", {}),
        (".svg", {}),
    ]:
        path = stem.with_suffix(extension)
        fig.savefig(path, bbox_inches="tight", **options)
        outputs.append(path)
    plt.close(fig)
    return outputs


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


# ======================================================================
# Publication plotting defaults
# ======================================================================

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ======================================================================
# Load frozen data
# ======================================================================

internal_performance = pd.read_csv(SOURCES["Internal model performance"])
linear_effects = pd.read_csv(SOURCES["Linear effect summary"])
tree_rules = pd.read_csv(SOURCES["Conditional tree rules"])
external_performance = pd.read_csv(SOURCES["External model performance"])
external_predictions = pd.read_csv(SOURCES["External predictions versus actual values"])
external_rule_validation = pd.read_csv(SOURCES["External conditional rule validation"])
sensitivity = pd.read_csv(SOURCES["Global sensitivity indices"])

with SOURCES["External validation quality control"].open("r", encoding="utf-8") as handle:
    external_validation_checks = json.load(handle)

print("FROZEN TABLE SCHEMA AUDIT")
print("-" * 78)
for table_name, dataframe in [
    ("Internal model performance", internal_performance),
    ("Linear effect summary", linear_effects),
    ("Conditional tree rules", tree_rules),
    ("External model performance", external_performance),
    ("External predictions versus actual values", external_predictions),
    ("External conditional rule validation", external_rule_validation),
    ("Global sensitivity indices", sensitivity),
]:
    print(f"{table_name}: {len(dataframe)} rows")
    print("Columns: " + " | ".join(map(str, dataframe.columns)))
    print("")


# ======================================================================
# Structural checks
# ======================================================================

checks = {
    "source_files_present": True,
    "source_row_counts": {
        "internal_model_performance": int(len(internal_performance)),
        "linear_effect_summary": int(len(linear_effects)),
        "conditional_tree_rules": int(len(tree_rules)),
        "external_model_performance": int(len(external_performance)),
        "external_predictions_versus_actual_values": int(len(external_predictions)),
        "external_conditional_rule_validation": int(len(external_rule_validation)),
        "global_sensitivity_indices": int(len(sensitivity)),
    },
}

if len(internal_performance) != 12:
    raise RuntimeError(
        f"Expected 12 internal policy-outcome rows, found {len(internal_performance)}."
    )

if len(linear_effects) != 72:
    raise RuntimeError(
        f"Expected 72 linear-effect rows, found {len(linear_effects)}."
    )

if len(tree_rules) != 90:
    raise RuntimeError(
        f"Expected 90 frozen conditional tree rules, found {len(tree_rules)}."
    )

if len(external_predictions) != 6144:
    raise RuntimeError(
        f"Expected 6144 external prediction rows, found {len(external_predictions)}."
    )

if len(external_rule_validation) != 90:
    raise RuntimeError(
        f"Expected 90 external rule-validation rows, found {len(external_rule_validation)}."
    )


# ======================================================================
# Canonical columns: internal performance
# ======================================================================

internal_policy_col = find_column(internal_performance, ["Policy"])
internal_target_col = find_column(internal_performance, ["Target"])

internal_columns = {
    "Median Benchmark Mean Absolute Error":
        find_column(internal_performance, ["Median MAE"]),
    "Linear Regression Mean Absolute Error":
        find_column(internal_performance, ["Linear MAE"]),
    "Regression Tree Mean Absolute Error":
        find_column(internal_performance, ["Tree MAE"]),

    "Median Benchmark Root Mean Squared Error":
        find_column(internal_performance, ["Median RMSE"]),
    "Linear Regression Root Mean Squared Error":
        find_column(internal_performance, ["Linear RMSE"]),
    "Regression Tree Root Mean Squared Error":
        find_column(internal_performance, ["Tree RMSE"]),

    "Median Benchmark R² (Coefficient of Determination)":
        find_column(internal_performance, ["Median R2"]),
    "Linear Regression R² (Coefficient of Determination)":
        find_column(internal_performance, ["Linear R2"]),
    "Regression Tree R² (Coefficient of Determination)":
        find_column(internal_performance, ["Tree R2"]),

    "Model Family with Lower Mean Absolute Error":
        find_column(internal_performance, ["Lower Internal-Test MAE Model"]),
}

internal_n_col = find_column(
    internal_performance,
    exact_candidates=["Internal Test N", "Internal Test Rows"],
    required_terms=["internal", "test"],
    forbidden_terms=["mae", "rmse", "r2", "median"],
)


# ======================================================================
# Canonical external performance table
# Supports either long format or wide format
# ======================================================================

external_policy_col = find_column(external_performance, ["Policy"])
external_target_col = find_column(external_performance, ["Target"])

external_model_col = None
for candidate in ["Model", "Model Family"]:
    try:
        external_model_col = find_column(external_performance, [candidate])
        break
    except KeyError:
        pass

external_long = external_model_col is not None

if external_long:
    external_mae_col = find_column(
        external_performance,
        exact_candidates=["External MAE", "MAE"],
        required_terms=["mae"],
    )
    external_rmse_col = find_column(
        external_performance,
        exact_candidates=["External RMSE", "RMSE"],
        required_terms=["rmse"],
    )
    external_r2_col = find_column(
        external_performance,
        exact_candidates=["External R2", "R2", "R-squared"],
        required_terms=["r2"],
    )

    external_pivot_rows = []
    for (policy, target), group in external_performance.groupby(
        [external_policy_col, external_target_col], sort=False
    ):
        row = {
            "Policy": display_policy(policy),
            "Outcome": display_target(target),
        }
        for _, item in group.iterrows():
            family = display_model(item[external_model_col])
            if family not in ["Linear Regression", "Regression Tree"]:
                continue
            row[f"{family} Mean Absolute Error"] = float(item[external_mae_col])
            row[f"{family} Root Mean Squared Error"] = float(item[external_rmse_col])
            row[f"{family} R² (Coefficient of Determination)"] = float(item[external_r2_col])

        if (
            "Linear Regression Mean Absolute Error" in row
            and "Regression Tree Mean Absolute Error" in row
        ):
            row["Model Family with Lower Mean Absolute Error"] = (
                "Linear Regression"
                if row["Linear Regression Mean Absolute Error"]
                < row["Regression Tree Mean Absolute Error"]
                else "Regression Tree"
            )
        external_pivot_rows.append(row)

    external_public = pd.DataFrame(external_pivot_rows)

else:
    wide_candidates = {
        "Linear Regression Mean Absolute Error": [
            "Linear External MAE",
            "External Linear MAE",
            "Linear MAE",
        ],
        "Regression Tree Mean Absolute Error": [
            "Tree External MAE",
            "External Tree MAE",
            "Tree MAE",
        ],
        "Linear Regression Root Mean Squared Error": [
            "Linear External RMSE",
            "External Linear RMSE",
            "Linear RMSE",
        ],
        "Regression Tree Root Mean Squared Error": [
            "Tree External RMSE",
            "External Tree RMSE",
            "Tree RMSE",
        ],
        "Linear Regression R² (Coefficient of Determination)": [
            "Linear External R2",
            "External Linear R2",
            "Linear R2",
        ],
        "Regression Tree R² (Coefficient of Determination)": [
            "Tree External R2",
            "External Tree R2",
            "Tree R2",
        ],
    }

    resolved = {}
    for public_name, candidates in wide_candidates.items():
        resolved[public_name] = find_column(external_performance, candidates)

    external_public = pd.DataFrame({
        "Policy": external_performance[external_policy_col].map(display_policy),
        "Outcome": external_performance[external_target_col].map(display_target),
    })
    for public_name, source_col in resolved.items():
        external_public[public_name] = pd.to_numeric(
            external_performance[source_col], errors="raise"
        )

    external_public["Model Family with Lower Mean Absolute Error"] = np.where(
        external_public["Linear Regression Mean Absolute Error"]
        < external_public["Regression Tree Mean Absolute Error"],
        "Linear Regression",
        "Regression Tree",
    )

if len(external_public) != 12:
    raise RuntimeError(
        f"Expected 12 external policy-outcome rows after reshaping, found {len(external_public)}."
    )


# ======================================================================
# Main Table 1 — Study design and validation structure
# ======================================================================

table_01 = pd.DataFrame(
    [
        ["Policies evaluated", 3],
        ["Uncertain model parameters", 6],
        ["Policy-outcome prediction problems", 12],
        ["Development sampling blocks", 410],
        ["Internal test sampling blocks", 102],
        ["Development observations per prediction problem", 820],
        ["Internal test observations per prediction problem", 204],
        ["Frozen interpretable models", 24],
        ["Fresh validation parameter vectors", 512],
        ["New Vensim simulation runs for fresh validation", 2048],
        ["Frozen conditional tree rules", 90],
    ],
    columns=["Design Element", "Value"],
)
save_dataframe(
    table_01,
    MAIN_TABLES / "Table_01_Study_Design_And_Validation_Structure.csv",
)


# ======================================================================
# Main Table 2 — Internal test performance
# ======================================================================

table_02 = pd.DataFrame({
    "Policy": internal_performance[internal_policy_col].map(display_policy),
    "Outcome": internal_performance[internal_target_col].map(display_target),
    "Internal Test Observations": pd.to_numeric(internal_performance[internal_n_col]),
})

for public_name, source_col in internal_columns.items():
    if public_name == "Model Family with Lower Mean Absolute Error":
        table_02[public_name] = internal_performance[source_col].map(display_model)
    else:
        table_02[public_name] = pd.to_numeric(internal_performance[source_col])

table_02 = table_02[
    [
        "Policy",
        "Outcome",
        "Internal Test Observations",
        "Median Benchmark Mean Absolute Error",
        "Linear Regression Mean Absolute Error",
        "Regression Tree Mean Absolute Error",
        "Median Benchmark Root Mean Squared Error",
        "Linear Regression Root Mean Squared Error",
        "Regression Tree Root Mean Squared Error",
        "Median Benchmark R² (Coefficient of Determination)",
        "Linear Regression R² (Coefficient of Determination)",
        "Regression Tree R² (Coefficient of Determination)",
        "Model Family with Lower Mean Absolute Error",
    ]
]

save_dataframe(
    table_02,
    MAIN_TABLES / "Table_02_Internal_Test_Model_Performance.csv",
)


# ======================================================================
# Main Table 3 — Fresh simulation validation performance
# ======================================================================

table_03 = external_public.copy()

preferred_external_columns = [
    "Policy",
    "Outcome",
    "Linear Regression Mean Absolute Error",
    "Regression Tree Mean Absolute Error",
    "Linear Regression Root Mean Squared Error",
    "Regression Tree Root Mean Squared Error",
    "Linear Regression R² (Coefficient of Determination)",
    "Regression Tree R² (Coefficient of Determination)",
    "Model Family with Lower Mean Absolute Error",
]
table_03 = table_03[preferred_external_columns]

save_dataframe(
    table_03,
    MAIN_TABLES / "Table_03_Fresh_Simulation_Validation_Model_Performance.csv",
)


# ======================================================================
# Main Table 4 — Internal-versus-external performance consistency
# ======================================================================

internal_for_merge = table_02[
    [
        "Policy",
        "Outcome",
        "Linear Regression Mean Absolute Error",
        "Regression Tree Mean Absolute Error",
        "Linear Regression R² (Coefficient of Determination)",
        "Regression Tree R² (Coefficient of Determination)",
        "Model Family with Lower Mean Absolute Error",
    ]
].copy()

internal_for_merge = internal_for_merge.rename(columns={
    "Linear Regression Mean Absolute Error":
        "Internal Linear Regression Mean Absolute Error",
    "Regression Tree Mean Absolute Error":
        "Internal Regression Tree Mean Absolute Error",
    "Linear Regression R² (Coefficient of Determination)":
        "Internal Linear Regression R² (Coefficient of Determination)",
    "Regression Tree R² (Coefficient of Determination)":
        "Internal Regression Tree R² (Coefficient of Determination)",
    "Model Family with Lower Mean Absolute Error":
        "Internal Model Family with Lower Mean Absolute Error",
})

external_for_merge = table_03[
    [
        "Policy",
        "Outcome",
        "Linear Regression Mean Absolute Error",
        "Regression Tree Mean Absolute Error",
        "Linear Regression R² (Coefficient of Determination)",
        "Regression Tree R² (Coefficient of Determination)",
        "Model Family with Lower Mean Absolute Error",
    ]
].copy()

external_for_merge = external_for_merge.rename(columns={
    "Linear Regression Mean Absolute Error":
        "External Linear Regression Mean Absolute Error",
    "Regression Tree Mean Absolute Error":
        "External Regression Tree Mean Absolute Error",
    "Linear Regression R² (Coefficient of Determination)":
        "External Linear Regression R² (Coefficient of Determination)",
    "Regression Tree R² (Coefficient of Determination)":
        "External Regression Tree R² (Coefficient of Determination)",
    "Model Family with Lower Mean Absolute Error":
        "External Model Family with Lower Mean Absolute Error",
})

table_04 = internal_for_merge.merge(
    external_for_merge,
    on=["Policy", "Outcome"],
    validate="one_to_one",
)

table_04["Same Lower-Error Model Family Internally and Externally"] = (
    table_04["Internal Model Family with Lower Mean Absolute Error"]
    == table_04["External Model Family with Lower Mean Absolute Error"]
)

save_dataframe(
    table_04,
    MAIN_TABLES / "Table_04_Internal_And_External_Performance_Consistency.csv",
)


# ======================================================================
# Main Table 5 — Conditional rule validation summary
# ======================================================================

validation_summary = (
    external_validation_checks
    .get("checks", {})
    .get("rule_validation", {})
)

if not validation_summary:
    raise RuntimeError(
        "The external validation quality-control file does not contain rule_validation."
    )

table_05 = pd.DataFrame(
    [
        ["Frozen conditional rules", validation_summary.get("frozen_rules_total")],
        [
            "Rules represented in fresh validation data",
            validation_summary.get("externally_represented_rules"),
        ],
        [
            "Minimum fresh validation observations within a rule",
            validation_summary.get("minimum_external_n_per_rule"),
        ],
        [
            "Maximum fresh validation observations within a rule",
            validation_summary.get("maximum_external_n_per_rule"),
        ],
        [
            "Rules replicating mean directional effect",
            validation_summary.get("rule_mean_direction_replication_count"),
        ],
        [
            "Total rules evaluated for mean directional replication",
            validation_summary.get("rule_mean_direction_replication_total"),
        ],
        [
            "Median run-level directional concordance, percent",
            validation_summary.get("median_run_level_direction_concordance_percent"),
        ],
        [
            "Minimum run-level directional concordance, percent",
            validation_summary.get("minimum_run_level_direction_concordance_percent"),
        ],
    ],
    columns=["Validation Element", "Value"],
)

save_dataframe(
    table_05,
    MAIN_TABLES / "Table_05_Conditional_Rule_Validation_Summary.csv",
)


# ======================================================================
# Supplementary Table 1 — Full linear effect summary
# ======================================================================

linear_policy_col = find_column(linear_effects, ["Policy"])
linear_target_col = find_column(linear_effects, ["Target"])
linear_parameter_col = find_column(linear_effects, ["Predictor", "Feature", "Parameter"])
linear_coefficient_col = find_column(
    linear_effects,
    exact_candidates=["Standardized Coefficient"],
    required_terms=["standardized", "coefficient"],
)
linear_rank_col = find_column(
    linear_effects,
    exact_candidates=["Absolute Rank Within Problem"],
    required_terms=["rank"],
)

supplementary_linear = linear_effects.copy()
supplementary_linear["Policy"] = supplementary_linear[linear_policy_col].map(display_policy)
supplementary_linear["Outcome"] = supplementary_linear[linear_target_col].map(display_target)
supplementary_linear["Parameter"] = supplementary_linear[linear_parameter_col].astype(str)
supplementary_linear["Standardized Coefficient"] = pd.to_numeric(
    supplementary_linear[linear_coefficient_col]
)
supplementary_linear["Absolute Effect Rank Within Prediction Problem"] = pd.to_numeric(
    supplementary_linear[linear_rank_col]
).astype(int)

supplementary_linear = supplementary_linear[
    [
        "Policy",
        "Outcome",
        "Parameter",
        "Standardized Coefficient",
        "Absolute Effect Rank Within Prediction Problem",
    ]
].sort_values(
    ["Policy", "Outcome", "Absolute Effect Rank Within Prediction Problem"]
)

save_dataframe(
    supplementary_linear,
    SUPPLEMENTARY_TABLES / "Supplementary_Table_01_Linear_Regression_Effect_Summary.csv",
)


# ======================================================================
# Supplementary Table 2 — Conditional tree rules, with full visible names
# ======================================================================

rules_policy_col = find_column(tree_rules, ["Policy"])
rules_target_col = find_column(tree_rules, ["Target"])
rules_readable_col = find_column(tree_rules, ["Rule Readable"])
rules_prediction_col = find_column(tree_rules, ["Leaf Predicted Improvement"])

rules_public = tree_rules.copy()
rules_public["Policy"] = rules_public[rules_policy_col].map(display_policy)
rules_public["Outcome"] = rules_public[rules_target_col].map(display_target)
rules_public["Conditional Rule"] = rules_public[rules_readable_col].astype(str)
rules_public["Predicted Improvement"] = pd.to_numeric(
    rules_public[rules_prediction_col]
)

rules_public["Conditional Rule Number"] = (
    rules_public.groupby(["Policy", "Outcome"]).cumcount() + 1
)

rule_optional_columns = []
for public_name, source_candidates in [
    ("Development Observations", ["Development N"]),
    ("Development Coverage Percent", ["Development Coverage Percent"]),
    ("Internal Test Observations", ["Internal Test N"]),
    ("Internal Test Coverage Percent", ["Internal Test Coverage Percent"]),
    ("Internal Test Mean Improvement", ["Internal Test Actual Mean Improvement"]),
    ("Internal Test Median Improvement", ["Internal Test Actual Median Improvement"]),
]:
    try:
        source = find_column(tree_rules, source_candidates)
        rules_public[public_name] = pd.to_numeric(tree_rules[source])
        rule_optional_columns.append(public_name)
    except KeyError:
        pass

rules_public = rules_public[
    [
        "Policy",
        "Outcome",
        "Conditional Rule Number",
        "Conditional Rule",
        "Predicted Improvement",
    ]
    + rule_optional_columns
]

save_dataframe(
    rules_public,
    SUPPLEMENTARY_TABLES / "Supplementary_Table_02_Conditional_Regression_Tree_Rules.csv",
)


# ======================================================================
# Supplementary Table 3 — External rule validation
# ======================================================================

external_rule_public = external_rule_validation.copy()

for column in list(external_rule_public.columns):
    if normalized(column) == normalized("Policy"):
        external_rule_public[column] = external_rule_public[column].map(display_policy)
    elif normalized(column) in {
        normalized("Target"),
        normalized("Rule Target"),
        normalized("Context Target"),
    }:
        external_rule_public[column] = external_rule_public[column].map(display_target)

external_rule_public = external_rule_public.rename(columns={
    "Target": "Outcome",
    "Target Metric": "Outcome",
    "Leaf Node ID": "Leaf Node Identifier",
    "Rule Readable": "Conditional Rule",
    "Leaf Prediction Frozen Before Simulation":
        "Frozen Leaf Prediction Before Simulation",
    "Tree Frozen Leaf Prediction":
        "Frozen Leaf Prediction Before Simulation",
    "External N": "External Validation Observations",
    "External Validation N": "External Validation Observations",
    "External Actual P25 Improvement":
        "External Actual 25th Percentile Improvement",
    "External Actual P75 Improvement":
        "External Actual 75th Percentile Improvement",
    "External Rule MAE":
        "External Rule Mean Absolute Error",
    "External MAE vs Frozen Leaf Prediction":
        "External Mean Absolute Error versus Frozen Leaf Prediction",
    "Development N": "Development Observations",
    "Original Internal Test N": "Original Internal Test Observations",
    "Internal Test N": "Internal Test Observations",
    "Rule ID": "Source Rule Identifier",
})

# The source identifier is retained only for provenance in the source files;
# the publication table uses a neutral sequential Conditional Rule Number.
if "Source Rule Identifier" in external_rule_public.columns:
    external_rule_public = external_rule_public.drop(
        columns=["Source Rule Identifier"]
    )

if "Outcome" in external_rule_public.columns:
    external_rule_public["Outcome"] = external_rule_public["Outcome"].map(
        display_target
    )

external_rule_public.insert(
    0,
    "Conditional Rule Number",
    np.arange(1, len(external_rule_public) + 1),
)

save_dataframe(
    external_rule_public,
    SUPPLEMENTARY_TABLES / "Supplementary_Table_03_Fresh_Validation_Of_Conditional_Rules.csv",
)


# ======================================================================
# Supplementary Table 4 — Global sensitivity, 512-block evidence
# ======================================================================

sensitivity_blocks_col = find_column(sensitivity, ["Blocks", "Sample_Blocks"])
sensitivity_outcome_col = find_column(sensitivity, ["Output", "Outcome"])
sensitivity_parameter_col = find_column(sensitivity, ["Parameter"])
sensitivity_first_order_col = find_column(sensitivity, ["S1"])
sensitivity_first_order_conf_col = find_column(sensitivity, ["S1_conf", "S1_conf_half_width"])
sensitivity_total_order_col = find_column(sensitivity, ["ST"])
sensitivity_total_order_conf_col = find_column(sensitivity, ["ST_conf", "ST_conf_half_width"])
sensitivity_first_rank_col = find_column(sensitivity, ["S1_Rank"])
sensitivity_total_rank_col = find_column(sensitivity, ["ST_Rank"])

sensitivity_512 = sensitivity[
    pd.to_numeric(sensitivity[sensitivity_blocks_col]) == 512
].copy()

if len(sensitivity_512) != 24:
    raise RuntimeError(
        f"Expected 24 sensitivity rows at 512 blocks, found {len(sensitivity_512)}."
    )

supplementary_sensitivity = pd.DataFrame({
    "Outcome": sensitivity_512[sensitivity_outcome_col].map(display_outcome),
    "Parameter": sensitivity_512[sensitivity_parameter_col].astype(str),
    "First-Order Sobol Sensitivity Index":
        pd.to_numeric(sensitivity_512[sensitivity_first_order_col]),
    "First-Order Sobol Sensitivity Index 95 Percent Confidence Half-Width":
        pd.to_numeric(sensitivity_512[sensitivity_first_order_conf_col]),
    "First-Order Sobol Sensitivity Rank":
        pd.to_numeric(sensitivity_512[sensitivity_first_rank_col]).astype(int),
    "Total-Order Sobol Sensitivity Index":
        pd.to_numeric(sensitivity_512[sensitivity_total_order_col]),
    "Total-Order Sobol Sensitivity Index 95 Percent Confidence Half-Width":
        pd.to_numeric(sensitivity_512[sensitivity_total_order_conf_col]),
    "Total-Order Sobol Sensitivity Rank":
        pd.to_numeric(sensitivity_512[sensitivity_total_rank_col]).astype(int),
})

supplementary_sensitivity = supplementary_sensitivity.sort_values(
    ["Outcome", "Total-Order Sobol Sensitivity Rank"]
)

save_dataframe(
    supplementary_sensitivity,
    SUPPLEMENTARY_TABLES / "Supplementary_Table_04_Global_Sensitivity_At_512_Sampling_Blocks.csv",
)


# ======================================================================
# Figure 1 — Internal R² (Coefficient of Determination)
# ======================================================================

plot_internal = table_02.copy()
plot_internal["Prediction Problem"] = [
    problem_label(policy, outcome)
    for policy, outcome in zip(plot_internal["Policy"], plot_internal["Outcome"])
]

positions = np.arange(len(plot_internal))
height = 0.36

fig, ax = plt.subplots(figsize=(10.5, 8.5))
ax.barh(
    positions - height / 2,
    plot_internal["Linear Regression R² (Coefficient of Determination)"],
    height=height,
    label="Linear Regression",
)
ax.barh(
    positions + height / 2,
    plot_internal["Regression Tree R² (Coefficient of Determination)"],
    height=height,
    label="Regression Tree",
)
ax.set_yticks(positions)
ax.set_yticklabels(plot_internal["Prediction Problem"])
ax.invert_yaxis()
ax.set_xlabel("R² (Coefficient of Determination)")
ax.set_title("Internal Test Predictive Performance Across the Twelve Policy-Outcome Problems")
ax.legend(frameon=False)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()

main_figure_files = []
main_figure_files += save_figure(
    fig,
    MAIN_FIGURES / "Main_Figure_01_Internal_Coefficient_Of_Determination",
)


# ======================================================================
# Figure 2 — External R² (Coefficient of Determination)
# ======================================================================

plot_external = table_03.copy()
plot_external["Prediction Problem"] = [
    problem_label(policy, outcome)
    for policy, outcome in zip(plot_external["Policy"], plot_external["Outcome"])
]

positions = np.arange(len(plot_external))

fig, ax = plt.subplots(figsize=(10.5, 8.5))
ax.barh(
    positions - height / 2,
    plot_external["Linear Regression R² (Coefficient of Determination)"],
    height=height,
    label="Linear Regression",
)
ax.barh(
    positions + height / 2,
    plot_external["Regression Tree R² (Coefficient of Determination)"],
    height=height,
    label="Regression Tree",
)
ax.set_yticks(positions)
ax.set_yticklabels(plot_external["Prediction Problem"])
ax.invert_yaxis()
ax.set_xlabel("R² (Coefficient of Determination)")
ax.set_title("Fresh Simulation Validation Predictive Performance")
ax.legend(frameon=False)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()

main_figure_files += save_figure(
    fig,
    MAIN_FIGURES / "Main_Figure_02_Fresh_Validation_Coefficient_Of_Determination",
)


# ======================================================================
# Figure 3 — Internal versus external R² (Coefficient of Determination)
# ======================================================================

fig, ax = plt.subplots(figsize=(7.5, 7.5))

for family in ["Linear Regression", "Regression Tree"]:
    internal_column = f"Internal {family} R² (Coefficient of Determination)"
    external_column = f"External {family} R² (Coefficient of Determination)"
    ax.scatter(
        table_04[internal_column],
        table_04[external_column],
        s=55,
        alpha=0.8,
        label=family,
    )

values = []
for family in ["Linear Regression", "Regression Tree"]:
    values.extend(table_04[f"Internal {family} R² (Coefficient of Determination)"].tolist())
    values.extend(table_04[f"External {family} R² (Coefficient of Determination)"].tolist())

lower = min(values)
upper = max(values)
padding = max(0.02, 0.05 * (upper - lower))
lower -= padding
upper += padding

ax.plot([lower, upper], [lower, upper], linestyle="--", linewidth=1.2)
ax.set_xlim(lower, upper)
ax.set_ylim(lower, upper)
ax.set_xlabel("Internal Test R² (Coefficient of Determination)")
ax.set_ylabel("Fresh Validation R² (Coefficient of Determination)")
ax.set_title("Stability of Predictive Performance from Internal Test to Fresh Validation")
ax.legend(frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()

main_figure_files += save_figure(
    fig,
    MAIN_FIGURES / "Main_Figure_03_Internal_Versus_External_Coefficient_Of_Determination",
)


# ======================================================================
# Figure 4 — Standardized linear regression effects
# ======================================================================

linear_plot = supplementary_linear.copy()
linear_plot["Prediction Problem"] = [
    problem_label(policy, outcome)
    for policy, outcome in zip(linear_plot["Policy"], linear_plot["Outcome"])
]

problem_order = (
    table_02.assign(
        **{
            "Prediction Problem": [
                problem_label(policy, outcome)
                for policy, outcome in zip(table_02["Policy"], table_02["Outcome"])
            ]
        }
    )["Prediction Problem"]
    .tolist()
)

parameter_order = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

fig, ax = plt.subplots(figsize=(12.5, 7.2))

x_positions = {problem: index for index, problem in enumerate(problem_order)}
offsets = np.linspace(-0.25, 0.25, len(parameter_order))

for parameter, offset in zip(parameter_order, offsets):
    subset = linear_plot[linear_plot["Parameter"] == parameter]
    xs = [x_positions[p] + offset for p in subset["Prediction Problem"]]
    ys = subset["Standardized Coefficient"]
    ax.scatter(xs, ys, s=45, alpha=0.85, label=parameter)

ax.axhline(0.0, linewidth=1.0)
ax.set_xticks(range(len(problem_order)))
ax.set_xticklabels(problem_order, rotation=75, ha="right")
ax.set_ylabel("Standardized Linear Regression Coefficient")
ax.set_title("Direction and Magnitude of Parameter Effects Across Policy-Outcome Problems")
ax.legend(frameon=False, ncol=2)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

main_figure_files += save_figure(
    fig,
    MAIN_FIGURES / "Main_Figure_04_Standardized_Linear_Regression_Effects",
)


# ======================================================================
# Figure 5 — Run-level directional concordance of frozen rules
# ======================================================================

concordance_col = find_column(
    external_rule_validation,
    exact_candidates=[
        "Run-Level Direction Concordance Percent",
        "External Run-Level Direction Concordance Percent",
        "Directional Concordance Percent",
    ],
    required_terms=["concordance", "percent"],
)

concordance = pd.to_numeric(
    external_rule_validation[concordance_col], errors="raise"
)

fig, ax = plt.subplots(figsize=(8.2, 5.8))
ax.hist(concordance, bins=12, edgecolor="black", linewidth=0.8)
median_value = float(np.median(concordance))
ax.axvline(
    median_value,
    linestyle="--",
    linewidth=1.3,
    label=f"Median = {median_value:.1f} percent",
)
ax.set_xlabel("Run-Level Directional Concordance, Percent")
ax.set_ylabel("Number of Conditional Rules")
ax.set_title("Fresh Validation Consistency of Frozen Conditional Regression-Tree Rules")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()

main_figure_files += save_figure(
    fig,
    MAIN_FIGURES / "Main_Figure_05_Conditional_Rule_Directional_Concordance",
)


# ======================================================================
# Supplementary figures — Predicted versus actual values for each problem
# ======================================================================

prediction_policy_col = find_column(external_predictions, ["Policy"])
prediction_target_col = find_column(external_predictions, ["Target"])

actual_col = None
for candidates in [
    ["Actual External Improvement"],
    ["Actual Improvement"],
    ["Observed Improvement"],
    ["Vensim Actual Improvement"],
]:
    try:
        actual_col = find_column(external_predictions, candidates)
        break
    except KeyError:
        pass

if actual_col is None:
    # Find one column containing "actual" and not "prediction".
    actual_col = find_column(
        external_predictions,
        required_terms=["actual"],
        forbidden_terms=["prediction"],
    )

linear_prediction_col = find_column(
    external_predictions,
    exact_candidates=[
        "Linear Regression Prediction",
        "Frozen Linear Regression Prediction",
    ],
    required_terms=["linear", "prediction"],
)

tree_prediction_col = find_column(
    external_predictions,
    exact_candidates=[
        "Regression Tree Prediction",
        "Frozen Regression Tree Prediction",
    ],
    required_terms=["tree", "prediction"],
)

supplementary_figure_files = []
prediction_figure_index = 1

grouped_prediction = external_predictions.groupby(
    [prediction_policy_col, prediction_target_col],
    sort=False,
)

if len(grouped_prediction) != 12:
    raise RuntimeError(
        f"Expected 12 prediction-problem groups, found {len(grouped_prediction)}."
    )

for (policy, target), group in grouped_prediction:
    actual = pd.to_numeric(group[actual_col], errors="raise")
    linear_prediction = pd.to_numeric(group[linear_prediction_col], errors="raise")
    tree_prediction = pd.to_numeric(group[tree_prediction_col], errors="raise")

    all_values = np.concatenate(
        [actual.to_numpy(), linear_prediction.to_numpy(), tree_prediction.to_numpy()]
    )
    lower = float(np.nanmin(all_values))
    upper = float(np.nanmax(all_values))
    padding = 0.05 * (upper - lower) if upper > lower else 1.0

    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.scatter(
        actual,
        linear_prediction,
        s=28,
        alpha=0.65,
        label="Linear Regression",
    )
    ax.scatter(
        actual,
        tree_prediction,
        s=28,
        alpha=0.65,
        label="Regression Tree",
    )
    ax.plot(
        [lower - padding, upper + padding],
        [lower - padding, upper + padding],
        linestyle="--",
        linewidth=1.1,
    )
    ax.set_xlim(lower - padding, upper + padding)
    ax.set_ylim(lower - padding, upper + padding)
    ax.set_xlabel("Actual Improvement from Fresh Vensim Simulation")
    ax.set_ylabel("Frozen Model Prediction")
    ax.set_title(
        f"{display_policy(policy)}\n{display_target(target)}"
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    supplementary_figure_files += save_figure(
        fig,
        SUPPLEMENTARY_FIGURES
        / f"Supplementary_Figure_{prediction_figure_index:02d}_Predicted_Versus_Actual",
    )
    prediction_figure_index += 1


# ======================================================================
# Supplementary figures — 512-block total-order global sensitivity
# ======================================================================

for outcome in supplementary_sensitivity["Outcome"].drop_duplicates():
    subset = supplementary_sensitivity[
        supplementary_sensitivity["Outcome"] == outcome
    ].sort_values("Total-Order Sobol Sensitivity Rank")

    y = np.arange(len(subset))

    fig, ax = plt.subplots(figsize=(8.2, 5.5))
    ax.barh(
        y,
        subset["Total-Order Sobol Sensitivity Index"],
        xerr=subset[
            "Total-Order Sobol Sensitivity Index 95 Percent Confidence Half-Width"
        ],
        capsize=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(subset["Parameter"])
    ax.invert_yaxis()
    ax.set_xlabel("Total-Order Sobol Sensitivity Index")
    ax.set_title(f"Global Sensitivity at 512 Sampling Blocks\n{outcome}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()

    supplementary_figure_files += save_figure(
        fig,
        SUPPLEMENTARY_FIGURES
        / f"Supplementary_Figure_{prediction_figure_index:02d}_Global_Sensitivity",
    )
    prediction_figure_index += 1


# ======================================================================
# Captions and notes
# ======================================================================

captions = """
PHASE 3 — PUBLICATION FIGURE AND TABLE CAPTIONS

MAIN FIGURES

Main Figure 1.
Internal test predictive performance across the twelve policy-outcome problems.
Bars show R² (Coefficient of Determination) for the frozen Linear Regression
and shallow Regression Tree models. Model selection and tuning were completed
using Development data only; the Internal Test data were not used for tuning.

Main Figure 2.
Fresh simulation validation predictive performance across the twelve
policy-outcome problems. Bars show R² (Coefficient of Determination) for the
same frozen Linear Regression and shallow Regression Tree models evaluated on
512 fresh parameter vectors.

Main Figure 3.
Internal-versus-external stability of R² (Coefficient of Determination).
Each point represents one policy-outcome problem for one model family.
The diagonal reference line indicates equal internal and fresh-validation
performance.

Main Figure 4.
Standardized Linear Regression coefficients for the six uncertain parameters
across the twelve policy-outcome prediction problems. Positive values indicate
higher predicted policy improvement as the parameter increases; negative
values indicate lower predicted policy improvement, conditional on the linear
model specification.

Main Figure 5.
Distribution of run-level directional concordance for the 90 frozen
conditional Regression Tree rules in the fresh simulation validation data.
All 90 rules replicated their mean directional effect, while run-level
directional consistency varied across rules.

SUPPLEMENTARY FIGURES

Supplementary Figures 1–12.
Predicted-versus-actual improvement for each policy-outcome problem in the
fresh Vensim simulation validation. Both frozen model families are shown
against the same actual simulated outcomes.

Supplementary Figures 13–16.
Total-order Sobol sensitivity indices at 512 sampling blocks, with 95 percent
confidence half-widths, for the four primary System Dynamics outcomes.

MAIN TABLES

Table 1.
Study design and validation structure.

Table 2.
Internal test performance of the Median Benchmark, Linear Regression, and
Regression Tree models across the twelve policy-outcome problems.

Table 3.
Fresh simulation validation performance of the frozen Linear Regression and
Regression Tree models.

Table 4.
Internal-versus-external consistency of Mean Absolute Error and
R² (Coefficient of Determination).

Table 5.
Summary of external validation of the 90 frozen conditional Regression Tree
rules.

INTERPRETATION LIMITATION

The fresh validation is simulation-based and out-of-design. The ground truth
is generated by fresh runs of the same underlying System Dynamics model.
These results therefore assess generalization within the defined simulation
space and do not constitute empirical real-world external validation.
""".strip()

(OUTPUT / "Publication_Captions_And_Notes.txt").write_text(
    captions,
    encoding="utf-8",
)


# ======================================================================
# Persian README
# ======================================================================

readme = f"""
# خروجی‌های انتشار فاز 3

این پوشه فقط از خروجی‌های Frozen موجود در 09_FINAL ساخته شده است.

## حفاظت علمی
- هیچ مدل جدیدی آموزش داده نشده است.
- هیچ مدل موجودی دوباره تنظیم نشده است.
- هیچ Rule تغییر نکرده است.
- هیچ Prediction دوباره تولید نشده است.
- هیچ فایل علمی در 09_FINAL تغییر نکرده است.

## ساختار خروجی
- 01_Main_Figures: شکل‌های اصلی مقاله
- 02_Supplementary_Figures: شکل‌های مکمل
- 03_Main_Tables: جدول‌های اصلی مقاله
- 04_Supplementary_Tables: جدول‌های مکمل
- 05_Quality_Control: کنترل ساخت، شمارش فایل‌ها، Hash و provenance

## استاندارد نام‌گذاری
در عنوان‌ها، محورها، جدول‌ها و Captionها از نام کامل متغیرها و معیارها استفاده شده است.
تنها استثنا R² است که همیشه به صورت:
R² (Coefficient of Determination)
نوشته شده است.

## تعداد مورد انتظار
- 5 شکل اصلی، هرکدام در سه فرمت Portable Network Graphics با وضوح 600 dots per inch، Portable Document Format و Scalable Vector Graphics
- 16 شکل مکمل، هرکدام در همین سه فرمت
- 5 جدول اصلی
- 4 جدول مکمل
""".strip()

(OUTPUT / "README_Persian.md").write_text(readme, encoding="utf-8")


# ======================================================================
# Final output manifest
# ======================================================================

all_created_files = [
    path
    for path in OUTPUT.rglob("*")
    if path.is_file()
]

manifest_rows = []
for path in sorted(all_created_files):
    manifest_rows.append({
        "File": str(path.relative_to(ROOT)),
        "Size Bytes": int(path.stat().st_size),
        "Secure Hash Algorithm 256 Digest": sha256_file(path),
    })

manifest = pd.DataFrame(manifest_rows)
save_dataframe(
    manifest,
    QUALITY_CONTROL / "Publication_Output_File_Integrity_Manifest.csv",
)


# ======================================================================
# Final quality-control report
# ======================================================================

main_png_count = len(list(MAIN_FIGURES.glob("*.png")))
main_pdf_count = len(list(MAIN_FIGURES.glob("*.pdf")))
main_svg_count = len(list(MAIN_FIGURES.glob("*.svg")))

supp_png_count = len(list(SUPPLEMENTARY_FIGURES.glob("*.png")))
supp_pdf_count = len(list(SUPPLEMENTARY_FIGURES.glob("*.pdf")))
supp_svg_count = len(list(SUPPLEMENTARY_FIGURES.glob("*.svg")))

main_table_count = len(list(MAIN_TABLES.glob("*.csv")))
supp_table_count = len(list(SUPPLEMENTARY_TABLES.glob("*.csv")))

same_family_count = int(
    table_04[
        "Same Lower-Error Model Family Internally and Externally"
    ].sum()
)

quality_control_report = {
    "status": "PASSED",
    "scientific_protection": {
        "models_retrained": False,
        "models_retuned": False,
        "rules_modified": False,
        "predictions_regenerated": False,
        "source_files_modified": False,
    },
    "source_row_checks": checks["source_row_counts"],
    "publication_output_counts": {
        "main_figures_portable_network_graphics": main_png_count,
        "main_figures_portable_document_format": main_pdf_count,
        "main_figures_scalable_vector_graphics": main_svg_count,
        "supplementary_figures_portable_network_graphics": supp_png_count,
        "supplementary_figures_portable_document_format": supp_pdf_count,
        "supplementary_figures_scalable_vector_graphics": supp_svg_count,
        "main_tables": main_table_count,
        "supplementary_tables": supp_table_count,
    },
    "expected_output_counts": {
        "main_figures_each_format": 5,
        "supplementary_figures_each_format": 16,
        "main_tables": 5,
        "supplementary_tables": 4,
    },
    "performance_consistency": {
        "policy_outcome_problems": 12,
        "same_lower_mean_absolute_error_model_family_internal_and_external":
            same_family_count,
    },
    "rule_validation": {
        "frozen_rules": validation_summary.get("frozen_rules_total"),
        "rules_replicating_mean_direction":
            validation_summary.get("rule_mean_direction_replication_count"),
        "median_run_level_directional_concordance_percent":
            validation_summary.get("median_run_level_direction_concordance_percent"),
        "minimum_run_level_directional_concordance_percent":
            validation_summary.get("minimum_run_level_direction_concordance_percent"),
    },
}

expected = quality_control_report["expected_output_counts"]
actual = quality_control_report["publication_output_counts"]

failures = []
if main_png_count != expected["main_figures_each_format"]:
    failures.append(f"Main Portable Network Graphics count: {main_png_count}")
if main_pdf_count != expected["main_figures_each_format"]:
    failures.append(f"Main Portable Document Format count: {main_pdf_count}")
if main_svg_count != expected["main_figures_each_format"]:
    failures.append(f"Main Scalable Vector Graphics count: {main_svg_count}")
if supp_png_count != expected["supplementary_figures_each_format"]:
    failures.append(f"Supplementary Portable Network Graphics count: {supp_png_count}")
if supp_pdf_count != expected["supplementary_figures_each_format"]:
    failures.append(f"Supplementary Portable Document Format count: {supp_pdf_count}")
if supp_svg_count != expected["supplementary_figures_each_format"]:
    failures.append(f"Supplementary Scalable Vector Graphics count: {supp_svg_count}")
if main_table_count != expected["main_tables"]:
    failures.append(f"Main table count: {main_table_count}")
if supp_table_count != expected["supplementary_tables"]:
    failures.append(f"Supplementary table count: {supp_table_count}")
if same_family_count != 12:
    failures.append(
        "Internal-versus-external lower-error model-family agreement is not 12 of 12."
    )

if failures:
    quality_control_report["status"] = "FAILED"
    quality_control_report["failures"] = failures

with (
    QUALITY_CONTROL / "Publication_Figures_And_Tables_Quality_Control.json"
).open("w", encoding="utf-8") as handle:
    json.dump(
        quality_control_report,
        handle,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

if failures:
    raise RuntimeError(
        "Publication output quality control FAILED:\n- "
        + "\n- ".join(failures)
    )

print("=" * 78)
print("PHASE 3 PUBLICATION FIGURES AND TABLES COMPLETE")
print("=" * 78)
print("Scientific source package: 09_FINAL")
print("Source files modified: NO")
print("Models retrained: NO")
print("Models retuned: NO")
print("Conditional rules modified: NO")
print("")
print(f"Main figures: {main_png_count} figures in Portable Network Graphics, Portable Document Format, and Scalable Vector Graphics")
print(f"Supplementary figures: {supp_png_count} figures in Portable Network Graphics, Portable Document Format, and Scalable Vector Graphics")
print(f"Main tables: {main_table_count}")
print(f"Supplementary tables: {supp_table_count}")
print(
    "Internal/external lower Mean Absolute Error model-family agreement: "
    f"{same_family_count}/12"
)
print(
    "Conditional rules replicating mean directional effect: "
    f"{validation_summary.get('rule_mean_direction_replication_count')}/"
    f"{validation_summary.get('rule_mean_direction_replication_total')}"
)
print("")
print(f"Output folder: {OUTPUT}")
print("Final Quality Control status: PASSED")
