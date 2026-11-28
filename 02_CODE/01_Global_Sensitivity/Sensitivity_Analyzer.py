# -*- coding: utf-8 -*-
"""
Generate_Data_Checks_Full.py

Purpose:
Re-run and persist the complete data-validation audit requested by the research advisor,
without changing the Vensim model, uncertainty ranges, samples, or simulation output.

This script DOES NOT modify the large Vensim export. It reads it locally and writes:
    Analysis_Results/Data_Checks_Full.json

It also checks whether the existing Outcome_Metrics.csv reproduces from the large export.
"""

from pathlib import Path
import hashlib
import json
import re
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd


# =========================================================
# Paths and fixed analysis settings actually used
# =========================================================

project_folder = Path(__file__).resolve().parent
design_folder = project_folder / "Design_Files"
results_folder = project_folder / "Analysis_Results"
results_folder.mkdir(exist_ok=True)

export_file = design_folder / "Global_Sensitivity_Base_Model_Export.tab"
sample_file = design_folder / "Global_Sensitivity_Samples.tab"
map_file = design_folder / "Simulation_Row_Map.tab"
design_file = design_folder / "Sensitivity_Design.json"
model_file = design_folder / "Reference_Model.mdl"
metrics_file = results_folder / "Outcome_Metrics.csv"
output_json = results_folder / "Data_Checks_Full.json"

parameter_tolerance = 1e-6
metric_reproduction_tolerance = 1e-10

bootstrap_settings = {
    "SALib_function": "SALib.analyze.sobol.analyze",
    "calc_second_order": False,
    "num_resamples": 2000,
    "conf_level": 0.95,
    "seed": 20260920,
    "uncertainty_output_interpretation": (
        "S1_conf and ST_conf are reported as 95% confidence half-widths; "
        "lower/upper values were formed as estimate ± half-width."
    ),
}

parameter_names = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

stocks = [
    "Unresolved Candidate Pool",
    "Human Cognitive Evaluation Capability",
    "Validated Organizational Knowledge Base",
    "Active Innovation Portfolio",
]

primary_metric_names = {
    "Unresolved Candidate Pool": "Unresolved Candidate Pool - Time Average",
    "Human Cognitive Evaluation Capability": "Human Cognitive Evaluation Capability - Month 60",
    "Validated Organizational Knowledge Base": "Validated Organizational Knowledge Base - Month 60",
    "Active Innovation Portfolio": "Active Innovation Portfolio - Month 60",
}

supplementary_metric_names = [
    "Unresolved Candidate Pool - Maximum",
    "Unresolved Candidate Pool - Month 60",
    "Human Cognitive Evaluation Capability - Minimum",
    "Validated Organizational Knowledge Base - Change from Initial",
    "Active Innovation Portfolio - Time Average",
]

expected_rows = 2048
expected_blocks = 256
expected_points = 1921
start_time = 0.0
end_time = 60.0
save_interval = 0.03125
time = np.linspace(start_time, end_time, expected_points)


# =========================================================
# Helpers
# =========================================================

def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def parse_stock_initial_values(model_text: str):
    found = {}
    for stock in stocks:
        # Capture the second argument of INTEG(..., initial_value)
        pattern = re.compile(
            re.escape(stock)
            + r"\s*=\s*INTEG\s*\(\s*.*?,\s*"
            + r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*\)",
            flags=re.IGNORECASE | re.DOTALL,
        )
        m = pattern.search(model_text)
        found[stock] = float(m.group(1)) if m else None
    return found


# =========================================================
# Report skeleton
# =========================================================

report = {
    "report_name": "Data_Checks_Full",
    "report_purpose": (
        "Full persisted re-run of the data-validation checks requested by the research advisor."
    ),
    "model_or_design_changed": False,
    "large_vensim_export_modified": False,
    "executed_controls": {},
    "not_executed_controls": [],
    "errors": [],
    "warnings": [],
}


# =========================================================
# Required-file existence
# =========================================================

required = [
    export_file,
    sample_file,
    map_file,
    design_file,
    model_file,
    metrics_file,
]

missing = [str(p) for p in required if not p.exists()]

report["required_files"] = {
    "all_present": len(missing) == 0,
    "missing": missing,
}

if missing:
    report["errors"].append("One or more required files are missing.")
    output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    raise SystemExit(f"Missing required files: {missing}")


# =========================================================
# File fingerprints
# =========================================================

print("1/8 Computing file fingerprints...")

report["file_fingerprints_sha256"] = {
    export_file.name: sha256_file(export_file),
    sample_file.name: sha256_file(sample_file),
    map_file.name: sha256_file(map_file),
    design_file.name: sha256_file(design_file),
    model_file.name: sha256_file(model_file),
    metrics_file.name: sha256_file(metrics_file),
}

report["input_export"] = {
    "filename": export_file.name,
    "size_bytes": export_file.stat().st_size,
    "sha256": report["file_fingerprints_sha256"][export_file.name],
}


# =========================================================
# Header / time-point structure
# =========================================================

print("2/8 Checking header and saved time-point structure...")

with export_file.open("r", encoding="utf-8-sig", errors="replace") as f:
    headers = f.readline().rstrip("\r\n").split("\t")

time_structure = {}
header_ok = True

for stock in stocks:
    expected_cols = [f"T{i} {stock}" for i in range(1, expected_points + 1)]
    actual_cols = [h for h in headers if h.endswith(" " + stock)]
    exact_sequence = actual_cols == expected_cols
    item = {
        "saved_time_points": len(actual_cols),
        "expected_saved_time_points": expected_points,
        "first_expected_column_present": f"T1 {stock}" in headers,
        "last_expected_column_present": f"T{expected_points} {stock}" in headers,
        "exact_T1_to_T1921_sequence": exact_sequence,
    }
    time_structure[stock] = item
    if not (
        item["saved_time_points"] == expected_points
        and item["first_expected_column_present"]
        and item["last_expected_column_present"]
        and exact_sequence
    ):
        header_ok = False

report["executed_controls"]["time_point_structure"] = {
    "executed": True,
    "passed": header_ok,
    "results": time_structure,
    "time_mapping": {
        "T1_month": 0.0,
        "T1921_month": 60.0,
        "save_interval_month": save_interval,
        "mapping_formula": "month = (T_index - 1) * 0.03125",
        "verification": (
            "1921 points span 0..60 inclusive because "
            "(1921 - 1) * 0.03125 = 60."
        ),
    },
}


# =========================================================
# Design, map, and parameter-vector checks
# =========================================================

print("3/8 Checking sample vectors and 8-row block structure...")

samples = pd.read_csv(sample_file, sep="\t")
row_map = pd.read_csv(map_file, sep="\t")
with design_file.open("r", encoding="utf-8-sig") as f:
    design = json.load(f)

design_parameter_names = [p["name"] for p in design["parameters"]]

sample_structure_ok = (
    len(samples) == expected_rows
    and all(p in samples.columns for p in parameter_names)
)

block_errors = []
sample_vector_structure_errors = []

if len(row_map) == expected_rows and row_map["Sampling Block"].nunique() == expected_blocks:
    for block_num in range(1, expected_blocks + 1):
        m = row_map[row_map["Sampling Block"] == block_num]
        if len(m) != 8:
            block_errors.append({
                "block": block_num,
                "reason": f"row_count={len(m)}"
            })
            continue

        roles = m["Row Role"].tolist()
        replaced = m["Replaced Parameter"].iloc[1:7].tolist()

        if roles[0] != "First independent vector":
            block_errors.append({"block": block_num, "reason": "first role mismatch"})
        if roles[-1] != "Second independent vector":
            block_errors.append({"block": block_num, "reason": "last role mismatch"})
        if roles[1:7] != ["Single parameter replacement"] * 6:
            block_errors.append({"block": block_num, "reason": "middle roles mismatch"})
        if replaced != parameter_names:
            block_errors.append({"block": block_num, "reason": "replaced-parameter order mismatch"})

        # Strong verification directly from sample vectors: A, six A_Bi, B
        start = (block_num - 1) * 8
        b = samples.iloc[start:start + 8][parameter_names].to_numpy(dtype=float)
        if b.shape != (8, 6):
            sample_vector_structure_errors.append({
                "block": block_num,
                "reason": "sample block shape mismatch",
            })
            continue
        A = b[0]
        B = b[7]
        for j in range(6):
            expected = A.copy()
            expected[j] = B[j]
            if not np.array_equal(b[1 + j], expected):
                sample_vector_structure_errors.append({
                    "block": block_num,
                    "hybrid_index": j + 1,
                    "parameter": parameter_names[j],
                })
else:
    block_errors.append({"reason": "row-map row count or block count mismatch"})

block_structure_passed = (
    len(block_errors) == 0
    and len(sample_vector_structure_errors) == 0
)

report["executed_controls"]["sampling_design_and_block_structure"] = {
    "executed": True,
    "passed": block_structure_passed,
    "sample_rows": len(samples),
    "map_rows": len(row_map),
    "unique_blocks": int(row_map["Sampling Block"].nunique()),
    "expected_blocks": expected_blocks,
    "rows_per_block": 8,
    "parameter_order_from_design_json": design_parameter_names,
    "parameter_order_used_for_hybrids": parameter_names,
    "row_map_errors": block_errors[:50],
    "sample_vector_structure_errors": sample_vector_structure_errors[:50],
}


# =========================================================
# Reference-model initial values
# =========================================================

print("4/8 Parsing initial stock values from Reference_Model.mdl...")

model_text = model_file.read_text(encoding="utf-8-sig", errors="replace")
reference_initials = parse_stock_initial_values(model_text)

if any(v is None for v in reference_initials.values()):
    report["errors"].append(
        "Could not parse one or more stock initial values from Reference_Model.mdl."
    )

report["reference_model_initial_values"] = reference_initials


# =========================================================
# Read the large export in chunks and perform all numeric checks
# Also reproduce the metrics in the same pass.
# =========================================================

print("5/8 Reading the large Vensim export and running full numeric checks...")

time_columns = {
    stock: [f"T{i} {stock}" for i in range(1, expected_points + 1)]
    for stock in stocks
}

usecols = ["Simulation"] + parameter_names
for stock in stocks:
    usecols.extend(time_columns[stock])

numeric = {}
for stock in stocks:
    numeric[stock] = {
        "missing_count": 0,
        "infinite_count": 0,
        "negative_count": 0,
        "minimum": np.inf,
        "maximum": -np.inf,
        "initial_minimum": np.inf,
        "initial_maximum": -np.inf,
        "max_abs_initial_difference_from_reference": 0.0,
    }

numeric["Human Cognitive Evaluation Capability"]["above_100_count"] = 0

parameter_missing = {p: 0 for p in parameter_names}
parameter_infinite = {p: 0 for p in parameter_names}

sim_ids = []
reproduced_parts = []
rows_read = 0

reader = pd.read_csv(
    export_file,
    sep="\t",
    usecols=usecols,
    chunksize=32,
)

for chunk in reader:
    rows_read += len(chunk)
    sim_ids.extend(chunk["Simulation"].tolist())

    for p in parameter_names:
        vals = pd.to_numeric(chunk[p], errors="coerce").to_numpy(dtype=float)
        parameter_missing[p] += int(np.isnan(vals).sum())
        parameter_infinite[p] += int(np.isinf(vals).sum())

    stock_arrays = {}
    for stock in stocks:
        arr = chunk[time_columns[stock]].to_numpy(dtype=float)
        stock_arrays[stock] = arr

        numeric[stock]["missing_count"] += int(np.isnan(arr).sum())
        numeric[stock]["infinite_count"] += int(np.isinf(arr).sum())

        finite_mask = np.isfinite(arr)
        finite_vals = arr[finite_mask]

        if finite_vals.size:
            numeric[stock]["negative_count"] += int((finite_vals < 0).sum())
            numeric[stock]["minimum"] = min(
                numeric[stock]["minimum"],
                float(finite_vals.min()),
            )
            numeric[stock]["maximum"] = max(
                numeric[stock]["maximum"],
                float(finite_vals.max()),
            )

        initial_vals = arr[:, 0]
        finite_initials = initial_vals[np.isfinite(initial_vals)]
        if finite_initials.size:
            numeric[stock]["initial_minimum"] = min(
                numeric[stock]["initial_minimum"],
                float(finite_initials.min()),
            )
            numeric[stock]["initial_maximum"] = max(
                numeric[stock]["initial_maximum"],
                float(finite_initials.max()),
            )

            ref = reference_initials.get(stock)
            if ref is not None:
                diff = np.abs(finite_initials - ref)
                numeric[stock]["max_abs_initial_difference_from_reference"] = max(
                    numeric[stock]["max_abs_initial_difference_from_reference"],
                    float(diff.max()),
                )

        if stock == "Human Cognitive Evaluation Capability":
            numeric[stock]["above_100_count"] += int(
                (finite_vals > 100).sum()
            )

    pool_values = stock_arrays["Unresolved Candidate Pool"]
    capability_values = stock_arrays["Human Cognitive Evaluation Capability"]
    knowledge_values = stock_arrays["Validated Organizational Knowledge Base"]
    innovation_values = stock_arrays["Active Innovation Portfolio"]

    reproduced_parts.append(pd.DataFrame({
        "Simulation": chunk["Simulation"].to_numpy(),
        "Substitution Erosion Rate": chunk["Substitution Erosion Rate"].to_numpy(),
        "Capability Recovery Time": chunk["Capability Recovery Time"].to_numpy(),
        "Knowledge Lifetime": chunk["Knowledge Lifetime"].to_numpy(),
        "Shortcut Evaluation Effort": chunk["Shortcut Evaluation Effort"].to_numpy(),
        "Innovation Maintenance Load": chunk["Innovation Maintenance Load"].to_numpy(),
        "Knowledge Capacity Gain": chunk["Knowledge Capacity Gain"].to_numpy(),
        "Unresolved Candidate Pool - Time Average":
            np.trapezoid(pool_values, x=time, axis=1) / 60.0,
        "Human Cognitive Evaluation Capability - Month 60":
            capability_values[:, -1],
        "Validated Organizational Knowledge Base - Month 60":
            knowledge_values[:, -1],
        "Active Innovation Portfolio - Month 60":
            innovation_values[:, -1],
        "Unresolved Candidate Pool - Maximum":
            np.max(pool_values, axis=1),
        "Unresolved Candidate Pool - Month 60":
            pool_values[:, -1],
        "Human Cognitive Evaluation Capability - Minimum":
            np.min(capability_values, axis=1),
        "Validated Organizational Knowledge Base - Change from Initial":
            knowledge_values[:, -1] - knowledge_values[:, 0],
        "Active Innovation Portfolio - Time Average":
            np.trapezoid(innovation_values, x=time, axis=1) / 60.0,
    }))

unique_ids = len(set(sim_ids))
duplicate_ids = rows_read - unique_ids
missing_simulation_ids = int(pd.Series(sim_ids).isna().sum())

id_sequence_exact = (
    sim_ids == list(range(1, expected_rows + 1))
)

report["executed_controls"]["simulation_rows_and_ids"] = {
    "executed": True,
    "passed": (
        rows_read == expected_rows
        and unique_ids == expected_rows
        and duplicate_ids == 0
        and missing_simulation_ids == 0
        and id_sequence_exact
    ),
    "rows": rows_read,
    "expected_rows": expected_rows,
    "unique_simulation_ids": unique_ids,
    "duplicate_simulation_ids": duplicate_ids,
    "missing_simulation_ids": missing_simulation_ids,
    "exact_sequence_1_to_2048": id_sequence_exact,
}

report["executed_controls"]["numeric_output_checks"] = {
    "executed": True,
    "results_by_stock": numeric,
    "parameter_missing_counts": parameter_missing,
    "parameter_infinite_counts": parameter_infinite,
}

numeric_pass = True
for stock in stocks:
    r = numeric[stock]
    if r["missing_count"] != 0 or r["infinite_count"] != 0 or r["negative_count"] != 0:
        numeric_pass = False
if numeric["Human Cognitive Evaluation Capability"]["above_100_count"] != 0:
    numeric_pass = False

report["executed_controls"]["numeric_output_checks"]["passed"] = numeric_pass


# =========================================================
# Parameter-vector match against Global_Sensitivity_Samples.tab
# =========================================================

print("6/8 Comparing output parameter values with the sample table...")

export_params = pd.read_csv(
    export_file,
    sep="\t",
    usecols=["Simulation"] + parameter_names,
)

param_diffs = {}
param_match_pass = len(export_params) == len(samples) == expected_rows

for p in parameter_names:
    out_vals = export_params[p].to_numpy(dtype=float)
    sample_vals = samples[p].to_numpy(dtype=float)
    diffs = np.abs(out_vals - sample_vals)
    max_diff = float(diffs.max())
    mismatch_count = int((diffs > parameter_tolerance).sum())
    param_diffs[p] = {
        "maximum_absolute_difference": max_diff,
        "tolerance": parameter_tolerance,
        "count_above_tolerance": mismatch_count,
    }
    if mismatch_count != 0:
        param_match_pass = False

report["executed_controls"]["parameter_values_vs_sample_table"] = {
    "executed": True,
    "passed": param_match_pass,
    "results": param_diffs,
}


# =========================================================
# Reproduce Outcome_Metrics.csv and compare numerically
# =========================================================

print("7/8 Reproducing Outcome_Metrics.csv from the original export...")

reproduced = pd.concat(reproduced_parts, ignore_index=True)
existing = pd.read_csv(metrics_file)

metric_repro = {
    "row_count_existing": len(existing),
    "row_count_reproduced": len(reproduced),
    "maximum_absolute_differences": {},
}

repro_pass = len(existing) == len(reproduced) == expected_rows

common_numeric_columns = [
    c for c in reproduced.columns
    if c in existing.columns and c != "Simulation"
]

for c in common_numeric_columns:
    a = existing[c].to_numpy(dtype=float)
    b = reproduced[c].to_numpy(dtype=float)
    d = np.abs(a - b)
    max_diff = float(d.max())
    metric_repro["maximum_absolute_differences"][c] = max_diff
    if max_diff > metric_reproduction_tolerance:
        repro_pass = False

if not np.array_equal(
    existing["Simulation"].to_numpy(),
    reproduced["Simulation"].to_numpy()
):
    repro_pass = False

metric_repro["tolerance"] = metric_reproduction_tolerance
metric_repro["passed"] = repro_pass

report["executed_controls"]["outcome_metrics_reproduction"] = {
    "executed": True,
    **metric_repro,
}


# =========================================================
# Method / versions / settings / final status
# =========================================================

print("8/8 Recording methods, versions, and final status...")

report["time_and_metric_method"] = {
    "simulation_start_month": start_time,
    "simulation_end_month": end_time,
    "saved_time_points": expected_points,
    "save_interval_month": save_interval,
    "T1_interpretation": "month 0",
    "T1921_interpretation": "month 60",
    "unresolved_candidate_pool_time_average": (
        "numpy.trapezoid(values, x=np.linspace(0,60,1921), axis=1) / 60.0"
    ),
    "active_innovation_portfolio_time_average": (
        "numpy.trapezoid(values, x=np.linspace(0,60,1921), axis=1) / 60.0"
    ),
    "endpoint_metrics": (
        "Month-60 metrics use the final saved column T1921."
    ),
}

report["sobol_settings_used"] = bootstrap_settings

report["library_versions"] = {
    "python": sys.version,
    "numpy": version("numpy"),
    "pandas": version("pandas"),
    "scipy": version("scipy"),
    "SALib": version("SALib"),
    "matplotlib": version("matplotlib"),
}

# Explicitly state which checks were performed now and which were not.
report["executed_controls_summary"] = {
    "simulation_count_and_unique_ids": True,
    "time_points_per_stock": True,
    "parameter_output_vs_sample_table": True,
    "eight_row_block_structure": True,
    "sample_vector_hybrid_structure": True,
    "missing_values": True,
    "infinite_values": True,
    "negative_stock_values": True,
    "stock_minimum_and_maximum": True,
    "human_capability_above_100": True,
    "initial_values_vs_reference_model": True,
    "time_mapping": True,
    "time_average_method_documented": True,
    "input_file_sha256": True,
    "library_versions": True,
    "sobol_resampling_settings_documented": True,
    "outcome_metrics_reproduced_from_export": True,
}

report["not_executed_controls"] = [
    "Vensim model re-simulation was NOT performed.",
    "Model calibration was NOT performed.",
    "Model equations, uncertainty ranges, sample vectors, and Vensim output were NOT changed.",
    "Independent second-order Sobol indices were NOT calculated because calc_second_order=False.",
    "This audit does not establish empirical validity of the model in the real world.",
]

# Overall pass is based only on executed, checkable controls.
executed_pass_flags = [
    report["executed_controls"]["time_point_structure"]["passed"],
    report["executed_controls"]["sampling_design_and_block_structure"]["passed"],
    report["executed_controls"]["simulation_rows_and_ids"]["passed"],
    report["executed_controls"]["numeric_output_checks"]["passed"],
    report["executed_controls"]["parameter_values_vs_sample_table"]["passed"],
    report["executed_controls"]["outcome_metrics_reproduction"]["passed"],
    all(v is not None for v in reference_initials.values()),
]

report["overall_status"] = "PASSED" if all(executed_pass_flags) and not report["errors"] else "FAILED"

# Highlight exact initial-condition maximum differences
report["maximum_initial_condition_differences"] = {
    stock: numeric[stock]["max_abs_initial_difference_from_reference"]
    for stock in stocks
}

# Add concise stock min/max table
report["stock_min_max_summary"] = {
    stock: {
        "minimum": numeric[stock]["minimum"],
        "maximum": numeric[stock]["maximum"],
        "negative_count": numeric[stock]["negative_count"],
        "missing_count": numeric[stock]["missing_count"],
        "infinite_count": numeric[stock]["infinite_count"],
        **(
            {"above_100_count": numeric[stock]["above_100_count"]}
            if stock == "Human Cognitive Evaluation Capability"
            else {}
        ),
    }
    for stock in stocks
}

output_json.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print()
print("FULL DATA CHECK COMPLETE")
print("Overall status:", report["overall_status"])
print("Saved:")
print(output_json)
