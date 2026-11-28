# -*- coding: utf-8 -*-
"""
Extension_Full_Check_And_Metrics.py

Full validation of the 2048 new Vensim sensitivity runs (blocks 257..512),
followed by extraction of the same outcome metrics used previously and creation
of a NEW combined 4096-row metrics file.

This script does NOT modify:
- the Vensim model,
- uncertainty ranges,
- sample vectors,
- the Vensim export,
- the previous Outcome_Metrics.csv.

Expected extension folder (current working folder):
    Global_Sensitivity_Base_Extension_Export.tab
    Global_Sensitivity_Samples_Extension.tab
    Simulation_Row_Map_Extension.tab
    Sensitivity_Design_Extension.json
    Reference_Model.mdl

Expected previous project folder:
    HISTORICAL_WORKSPACE/Sobel01_Global_Sensitivity_Analyzer_Windows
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
# Paths
# =========================================================

extension_folder = Path(__file__).resolve().parent
desktop = extension_folder.parent

previous_project = desktop / "Sobel01_Global_Sensitivity_Analyzer_Windows"
previous_metrics_file = previous_project / "Analysis_Results" / "Outcome_Metrics.csv"

export_file = extension_folder / "Global_Sensitivity_Base_Extension_Export.tab"
sample_file = extension_folder / "Global_Sensitivity_Samples_Extension.tab"
map_file = extension_folder / "Simulation_Row_Map_Extension.tab"
design_file = extension_folder / "Sensitivity_Design_Extension.json"
model_file = extension_folder / "Reference_Model.mdl"

results_folder = extension_folder / "Analysis_Results_Extension"
results_folder.mkdir(exist_ok=True)

checks_file = results_folder / "Data_Checks_Extension_Full.json"
extension_metrics_file = results_folder / "Outcome_Metrics_Extension.csv"
combined_metrics_file = results_folder / "Outcome_Metrics_4096.csv"


# =========================================================
# Constants
# =========================================================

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

expected_local_rows = 2048
expected_points = 1921
expected_blocks = 256

parameter_tolerance = 1e-6
start_time = 0.0
end_time = 60.0
save_interval = 0.03125
time = np.linspace(start_time, end_time, expected_points)


# =========================================================
# Helpers
# =========================================================

def sha256_file(path: Path, block_size=1024 * 1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def parse_stock_initial_values(model_text: str):
    found = {}
    for stock in stocks:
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
    "report_name": "Data_Checks_Extension_Full",
    "purpose": "Full audit of extension runs corresponding to global simulations 2049..4096.",
    "model_changed": False,
    "design_changed": False,
    "previous_metrics_overwritten": False,
    "executed_controls": {},
    "errors": [],
    "warnings": [],
}


# =========================================================
# Required files
# =========================================================

required_files = [
    export_file,
    sample_file,
    map_file,
    design_file,
    model_file,
    previous_metrics_file,
]

missing = [str(p) for p in required_files if not p.exists()]

report["required_files"] = {
    "all_present": len(missing) == 0,
    "missing": missing,
}

if missing:
    report["errors"].append("Required file(s) missing.")
    checks_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("ERROR: Missing required files:")
    for p in missing:
        print(" -", p)
    raise SystemExit(1)


# =========================================================
# File fingerprints
# =========================================================

print("1/8 Computing fingerprints...")

report["file_fingerprints_sha256"] = {
    export_file.name: sha256_file(export_file),
    sample_file.name: sha256_file(sample_file),
    map_file.name: sha256_file(map_file),
    design_file.name: sha256_file(design_file),
    model_file.name: sha256_file(model_file),
    "Previous Outcome_Metrics.csv": sha256_file(previous_metrics_file),
}

report["input_export"] = {
    "filename": export_file.name,
    "size_bytes": export_file.stat().st_size,
    "sha256": report["file_fingerprints_sha256"][export_file.name],
}


# =========================================================
# Header and time-point structure
# =========================================================

print("2/8 Checking export header and 1921 saved points...")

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
        "T1_present": f"T1 {stock}" in headers,
        "T1921_present": f"T1921 {stock}" in headers,
        "exact_T1_to_T1921_sequence": exact_sequence,
    }

    time_structure[stock] = item

    if not (
        item["saved_time_points"] == expected_points
        and item["T1_present"]
        and item["T1921_present"]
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
    },
}


# =========================================================
# Extension sample and row-map structure
# =========================================================

print("3/8 Checking extension samples and block mapping...")

samples = pd.read_csv(sample_file, sep="\t")
row_map = pd.read_csv(map_file, sep="\t")

sample_ok = (
    len(samples) == expected_local_rows
    and all(p in samples.columns for p in parameter_names)
)

map_errors = []

required_map_columns = [
    "Local Simulation Number",
    "Global Simulation Number",
    "Sampling Block",
    "Row Role",
    "Replaced Parameter",
]

for c in required_map_columns:
    if c not in row_map.columns:
        map_errors.append(f"Missing map column: {c}")

if not map_errors:
    if len(row_map) != expected_local_rows:
        map_errors.append(f"Map row count = {len(row_map)}, expected 2048")

    if row_map["Sampling Block"].nunique() != expected_blocks:
        map_errors.append(
            f"Unique extension blocks = {row_map['Sampling Block'].nunique()}, expected 256"
        )

    expected_local = list(range(1, 2049))
    expected_global = list(range(2049, 4097))
    expected_block_numbers = list(range(257, 513))

    if row_map["Local Simulation Number"].tolist() != expected_local:
        map_errors.append("Local Simulation Number is not exact 1..2048")

    if row_map["Global Simulation Number"].tolist() != expected_global:
        map_errors.append("Global Simulation Number is not exact 2049..4096")

    actual_blocks = sorted(row_map["Sampling Block"].unique().tolist())
    if actual_blocks != expected_block_numbers:
        map_errors.append("Sampling blocks are not exact 257..512")

    for block in range(257, 513):
        b = row_map[row_map["Sampling Block"] == block]
        if len(b) != 8:
            map_errors.append(f"Block {block} has {len(b)} rows, expected 8")
            continue

        roles = b["Row Role"].tolist()
        replaced = b["Replaced Parameter"].iloc[1:7].tolist()

        if roles[0] != "First independent vector":
            map_errors.append(f"Block {block}: first row role mismatch")
        if roles[-1] != "Second independent vector":
            map_errors.append(f"Block {block}: last row role mismatch")
        if roles[1:7] != ["Single parameter replacement"] * 6:
            map_errors.append(f"Block {block}: middle row-role mismatch")
        if replaced != parameter_names:
            map_errors.append(f"Block {block}: replaced-parameter order mismatch")

block_map_ok = sample_ok and len(map_errors) == 0

report["executed_controls"]["extension_design_and_mapping"] = {
    "executed": True,
    "passed": block_map_ok,
    "sample_rows": len(samples),
    "row_map_rows": len(row_map),
    "unique_sampling_blocks": int(row_map["Sampling Block"].nunique())
        if "Sampling Block" in row_map.columns else None,
    "expected_extension_blocks": "257..512",
    "local_simulation_mapping": "1..2048",
    "global_simulation_mapping": "2049..4096",
    "errors": map_errors[:100],
}


# =========================================================
# Parse reference-model initial values
# =========================================================

print("4/8 Reading reference-model initial values...")

model_text = model_file.read_text(encoding="utf-8-sig", errors="replace")
reference_initials = parse_stock_initial_values(model_text)

report["reference_model_initial_values"] = reference_initials

if any(v is None for v in reference_initials.values()):
    report["errors"].append("Could not parse one or more initial stock values from Reference_Model.mdl.")


# =========================================================
# Read extension export and run numeric checks + extract metrics
# =========================================================

print("5/8 Reading extension export and checking numeric values...")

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

sim_ids = []
metric_parts = []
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

        initial_values = arr[:, 0]
        initial_finite = initial_values[np.isfinite(initial_values)]

        if initial_finite.size:
            numeric[stock]["initial_minimum"] = min(
                numeric[stock]["initial_minimum"],
                float(initial_finite.min()),
            )
            numeric[stock]["initial_maximum"] = max(
                numeric[stock]["initial_maximum"],
                float(initial_finite.max()),
            )

            ref = reference_initials.get(stock)
            if ref is not None:
                max_diff = float(np.max(np.abs(initial_finite - ref)))
                numeric[stock]["max_abs_initial_difference_from_reference"] = max(
                    numeric[stock]["max_abs_initial_difference_from_reference"],
                    max_diff,
                )

        if stock == "Human Cognitive Evaluation Capability":
            numeric[stock]["above_100_count"] += int((finite_vals > 100).sum())

    pool_values = stock_arrays["Unresolved Candidate Pool"]
    capability_values = stock_arrays["Human Cognitive Evaluation Capability"]
    knowledge_values = stock_arrays["Validated Organizational Knowledge Base"]
    innovation_values = stock_arrays["Active Innovation Portfolio"]

    local_sim = chunk["Simulation"].to_numpy(dtype=int)
    global_sim = local_sim + 2048

    metric_parts.append(pd.DataFrame({
        "Simulation": global_sim,
        "Local Extension Simulation": local_sim,

        "Substitution Erosion Rate":
            chunk["Substitution Erosion Rate"].to_numpy(),

        "Capability Recovery Time":
            chunk["Capability Recovery Time"].to_numpy(),

        "Knowledge Lifetime":
            chunk["Knowledge Lifetime"].to_numpy(),

        "Shortcut Evaluation Effort":
            chunk["Shortcut Evaluation Effort"].to_numpy(),

        "Innovation Maintenance Load":
            chunk["Innovation Maintenance Load"].to_numpy(),

        "Knowledge Capacity Gain":
            chunk["Knowledge Capacity Gain"].to_numpy(),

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
duplicates = rows_read - unique_ids
missing_ids = int(pd.Series(sim_ids).isna().sum())
exact_local_sequence = sim_ids == list(range(1, 2049))

report["executed_controls"]["simulation_rows_and_ids"] = {
    "executed": True,
    "passed": (
        rows_read == 2048
        and unique_ids == 2048
        and duplicates == 0
        and missing_ids == 0
        and exact_local_sequence
    ),
    "rows": rows_read,
    "unique_local_simulation_ids": unique_ids,
    "duplicate_local_ids": duplicates,
    "missing_local_ids": missing_ids,
    "exact_local_sequence_1_to_2048": exact_local_sequence,
    "global_mapping_rule": "global_simulation = local_simulation + 2048",
}

numeric_pass = True
for stock in stocks:
    r = numeric[stock]
    if (
        r["missing_count"] != 0
        or r["infinite_count"] != 0
        or r["negative_count"] != 0
    ):
        numeric_pass = False

if numeric["Human Cognitive Evaluation Capability"]["above_100_count"] != 0:
    numeric_pass = False

report["executed_controls"]["numeric_output_checks"] = {
    "executed": True,
    "passed": numeric_pass,
    "results_by_stock": numeric,
}


# =========================================================
# Match extension output parameters against extension samples
# =========================================================

print("6/8 Matching output parameters to extension sample table...")

export_params = pd.read_csv(
    export_file,
    sep="\t",
    usecols=["Simulation"] + parameter_names,
)

parameter_comparison = {}
parameter_match_pass = (
    len(export_params) == 2048
    and len(samples) == 2048
)

for p in parameter_names:
    a = export_params[p].to_numpy(dtype=float)
    b = samples[p].to_numpy(dtype=float)

    diffs = np.abs(a - b)
    max_diff = float(diffs.max())
    above_tol = int((diffs > parameter_tolerance).sum())

    parameter_comparison[p] = {
        "maximum_absolute_difference": max_diff,
        "tolerance": parameter_tolerance,
        "count_above_tolerance": above_tol,
    }

    if above_tol != 0:
        parameter_match_pass = False

report["executed_controls"]["parameter_values_vs_extension_sample"] = {
    "executed": True,
    "passed": parameter_match_pass,
    "results": parameter_comparison,
}


# =========================================================
# Save extension metrics and create NEW combined 4096 metrics
# =========================================================

print("7/8 Saving extension metrics and creating 4096-row combined file...")

extension_metrics = pd.concat(metric_parts, ignore_index=True)

if len(extension_metrics) != 2048:
    report["errors"].append("Extracted extension metric row count is not 2048.")

extension_metrics.to_csv(extension_metrics_file, index=False)

previous_metrics = pd.read_csv(previous_metrics_file)

if len(previous_metrics) != 2048:
    report["errors"].append("Previous Outcome_Metrics.csv does not contain 2048 rows.")

# Preserve the original previous schema; extension-only helper column is not part of combined file.
extension_for_combine = extension_metrics.drop(
    columns=["Local Extension Simulation"]
)

previous_columns = previous_metrics.columns.tolist()
extension_columns = extension_for_combine.columns.tolist()

if previous_columns != extension_columns:
    report["errors"].append(
        "Previous and extension metric schemas differ; combined file was not created."
    )
    combined_created = False
else:
    combined = pd.concat(
        [previous_metrics, extension_for_combine],
        ignore_index=True
    )

    combined_sequence_ok = (
        len(combined) == 4096
        and combined["Simulation"].tolist() == list(range(1, 4097))
    )

    if not combined_sequence_ok:
        report["errors"].append(
            "Combined simulation sequence is not exact 1..4096."
        )
        combined_created = False
    else:
        combined.to_csv(combined_metrics_file, index=False)
        combined_created = True

report["executed_controls"]["metrics_outputs"] = {
    "executed": True,
    "extension_metrics_rows": len(extension_metrics),
    "extension_metrics_file": str(extension_metrics_file),
    "previous_metrics_rows": len(previous_metrics),
    "previous_metrics_file": str(previous_metrics_file),
    "previous_metrics_overwritten": False,
    "combined_4096_created": combined_created,
    "combined_file": str(combined_metrics_file) if combined_created else None,
}


# =========================================================
# Versions / methods / final status
# =========================================================

print("8/8 Writing full audit report...")

report["time_and_metric_method"] = {
    "start_month": start_time,
    "end_month": end_time,
    "saved_points": expected_points,
    "save_interval_month": save_interval,
    "T1": "month 0",
    "T1921": "month 60",
    "Unresolved Candidate Pool time average":
        "numpy.trapezoid(values, x=np.linspace(0,60,1921), axis=1) / 60.0",
    "Active Innovation Portfolio time average":
        "numpy.trapezoid(values, x=np.linspace(0,60,1921), axis=1) / 60.0",
}

report["library_versions"] = {
    "python": sys.version,
    "numpy": version("numpy"),
    "pandas": version("pandas"),
    "scipy": version("scipy"),
    "SALib": version("SALib"),
    "matplotlib": version("matplotlib"),
}

report["not_executed_in_this_script"] = [
    "No Vensim re-simulation was performed.",
    "No model equation, initial value, parameter range, distribution, or policy setting was changed.",
    "Sobol indices for 512 blocks were NOT calculated in this script.",
    "Convergence was NOT declared or inferred here.",
]

executed_pass_flags = [
    report["executed_controls"]["time_point_structure"]["passed"],
    report["executed_controls"]["extension_design_and_mapping"]["passed"],
    report["executed_controls"]["simulation_rows_and_ids"]["passed"],
    report["executed_controls"]["numeric_output_checks"]["passed"],
    report["executed_controls"]["parameter_values_vs_extension_sample"]["passed"],
    combined_created,
    all(v is not None for v in reference_initials.values()),
]

report["overall_status"] = (
    "PASSED"
    if all(executed_pass_flags) and not report["errors"]
    else "FAILED"
)

checks_file.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print()
print("===========================================")
print("EXTENSION FULL CHECK + METRICS COMPLETE")
print("===========================================")
print("Overall status:", report["overall_status"])
print()
print("Created:")
print(" -", checks_file)
print(" -", extension_metrics_file)
if combined_created:
    print(" -", combined_metrics_file)
print()
print("Previous Outcome_Metrics.csv was NOT overwritten.")
