# -*- coding: utf-8 -*-
"""
Policy_Analysis.py

Local Windows analysis for paired policy robustness under parameter uncertainty.

What this script DOES:
- Reads two Base sensitivity exports selected by the user.
- Reads six policy sensitivity exports from a selected Policy_Robustness folder.
- Reads the confirmed Sobol sample/design files.
- Performs strict quality-control checks before any final comparison.
- Reconstructs the 512 x 8-row Sobol block mapping when needed.
- Computes the same primary and supplementary outcome metrics used in the Base analysis.
- Performs paired, descriptive policy-vs-Base comparisons.
- Produces A-matrix (512 rows), B-matrix (512 rows), and supplementary all-4096 summaries.
- Produces figures, a Persian Word report, CSV tables, JSON audit, README, and a copy of this exact code.

What this script DOES NOT do:
- It does not change the Vensim model.
- It does not calibrate or re-simulate the model.
- It does not run machine learning.
- It does not bootstrap the 4096 Sobol rows or treat them as independent real-world observations.
- It does not declare a single "winning" policy.

Required packages:
    numpy
    pandas
    matplotlib
    python-docx

Install if needed:
    python -m pip install numpy pandas matplotlib python-docx
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import traceback
from dataclasses import dataclass
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.shared import Inches, Pt
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
except ImportError:
    print("ERROR: python-docx is not installed.")
    print("Run:")
    print("    python -m pip install python-docx")
    raise

import tkinter as tk
from tkinter import filedialog, messagebox


# ============================================================
# Study constants
# ============================================================

CODE_VERSION = "2.0.1-FINAL"

PARAMETERS = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

STOCKS = [
    "Unresolved Candidate Pool",
    "Human Cognitive Evaluation Capability",
    "Validated Organizational Knowledge Base",
    "Active Innovation Portfolio",
]

PRIMARY_METRICS = [
    "Unresolved Candidate Pool - Time Average",
    "Human Cognitive Evaluation Capability - Month 60",
    "Validated Organizational Knowledge Base - Month 60",
    "Active Innovation Portfolio - Month 60",
]

SUPPLEMENTARY_METRICS = [
    "Unresolved Candidate Pool - Month 60",
    "Unresolved Candidate Pool - Maximum",
    "Human Cognitive Evaluation Capability - Minimum",
    "Validated Organizational Knowledge Base - Change from Initial",
    "Active Innovation Portfolio - Time Average",
]

POLICIES = [
    "Policy_Adaptive_Admission_Control",
    "Policy_Protected_Evaluation",
    "Policy_Additional_Training_Time",
]

POLICY_FILES = {
    "Policy_Adaptive_Admission_Control": {
        1: "Policy_Adaptive_Admission_Control_Part_One.tab",
        2: "Policy_Adaptive_Admission_Control_Part_Two.tab",
    },
    "Policy_Protected_Evaluation": {
        1: "Policy_Protected_Evaluation_Part_One.tab",
        2: "Policy_Protected_Evaluation_Part_Two.tab",
    },
    "Policy_Additional_Training_Time": {
        1: "Policy_Additional_Training_Time_Part_One.tab",
        2: "Policy_Additional_Training_Time_Part_Two.tab",
    },
}

EXPECTED_ROWS_PER_PART = 2048
EXPECTED_BLOCKS = 512
ROWS_PER_BLOCK = 8
EXPECTED_TIME_POINTS = 1921
START_MONTH = 0.0
END_MONTH = 60.0
SAVE_INTERVAL_MONTH = 0.03125
TIME = np.linspace(START_MONTH, END_MONTH, EXPECTED_TIME_POINTS)

# Explicit numerical tolerances.
# They are numerical/file-precision tolerances, NOT managerial importance thresholds.
PARAM_ATOL = 1e-6
PARAM_RTOL = 1e-9
STATE_EQUAL_ATOL = 1e-6
STATE_EQUAL_RTOL = 1e-9
BOUND_ATOL = 1e-8
EFFECT_ATOL = 1e-6
EFFECT_RTOL = 1e-9
RELATIVE_DENOM_ATOL = 1e-9

CHUNK_SIZE = 32


# ============================================================
# Utility helpers
# ============================================================

class EssentialQCError(RuntimeError):
    pass


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def safe_pkg_version(name: str) -> str:
    try:
        return pkg_version(name)
    except Exception:
        return "unknown"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def to_py(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def json_dump(data, path: Path) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=to_py),
        encoding="utf-8",
    )


def read_tab_header(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        return f.readline().rstrip("\r\n").split("\t")


def numeric_close(a, b, atol=PARAM_ATOL, rtol=PARAM_RTOL) -> np.ndarray:
    return np.isclose(a, b, atol=atol, rtol=rtol, equal_nan=False)


def metric_effect_tolerance(base_values: np.ndarray) -> np.ndarray:
    return EFFECT_ATOL + EFFECT_RTOL * np.abs(base_values)


def improvement_direction(metric: str) -> int:
    # +1 means Policy - Base; -1 means Base - Policy.
    if metric == "Unresolved Candidate Pool - Time Average":
        return -1
    return +1


def classify_effect(improvement: np.ndarray, base: np.ndarray) -> np.ndarray:
    tol = metric_effect_tolerance(base)
    out = np.full(len(improvement), "Negligible", dtype=object)
    out[improvement > tol] = "Improved"
    out[improvement < -tol] = "Declined"
    return out


def sign_label(x: float) -> str:
    if x > EFFECT_ATOL:
        return "positive"
    if x < -EFFECT_ATOL:
        return "negative"
    return "near_zero"


# ============================================================
# Tkinter input selection
# ============================================================

def select_inputs():
    """
    Auto-discover the rebuilt Phase-2 study files from the same folder
    as this script. The row mapping is derived internally from the verified
    512-block x 8-row sample design, so no external row-map or design JSON
    is required.
    """
    project_dir = Path(__file__).resolve().parent

    required = {
        "base_part1": project_dir / "BaseRun_Part_One.tab",
        "base_part2": project_dir / "BaseRun_Part_Two.tab",
        "sample_part1": project_dir / "Global_Sensitivity_Samples.tab",
        "sample_part2": project_dir / "Global_Sensitivity_Samples_Extension.tab",
        "pre_qc": project_dir / "Phase2_Rebuild_Run_QC.json",
    }

    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        raise EssentialQCError(
            "Required rebuilt Phase-2 file(s) not found:\n"
            + "\n".join(missing)
        )

    return {
        "project_dir": project_dir,
        "base_parts": {
            1: required["base_part1"],
            2: required["base_part2"],
        },
        "sample_part1": required["sample_part1"],
        "sample_part2": required["sample_part2"],
        "pre_qc": required["pre_qc"],
        "policy_dir": project_dir,
        "output_parent": project_dir,
    }


# ============================================================
# Design/sample validation
# ============================================================

def load_samples(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    missing = [p for p in PARAMETERS if p not in df.columns]
    if missing:
        raise EssentialQCError(
            f"Sample file {path.name} is missing parameters: {missing}"
        )
    df = df[PARAMETERS].copy()
    if len(df) != EXPECTED_ROWS_PER_PART:
        raise EssentialQCError(
            f"{path.name}: expected {EXPECTED_ROWS_PER_PART} rows, found {len(df)}"
        )
    vals = df.to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise EssentialQCError(f"{path.name}: non-finite parameter values found.")
    return df


def verify_hybrid_blocks(full_samples: pd.DataFrame) -> Dict:
    vals = full_samples[PARAMETERS].to_numpy(dtype=float)
    if vals.shape != (4096, 6):
        raise EssentialQCError(
            f"Combined sample matrix must be 4096x6, found {vals.shape}."
        )

    failures = []
    max_abs_diff = 0.0

    for block in range(EXPECTED_BLOCKS):
        start = block * ROWS_PER_BLOCK
        A = vals[start]
        B = vals[start + 7]

        for j in range(6):
            observed = vals[start + 1 + j]
            expected = A.copy()
            expected[j] = B[j]
            d = np.abs(observed - expected)
            max_abs_diff = max(max_abs_diff, float(np.max(d)))
            if not np.allclose(observed, expected, atol=1e-12, rtol=1e-12):
                failures.append({
                    "block": block + 1,
                    "hybrid_parameter": PARAMETERS[j],
                    "max_abs_diff": float(np.max(d)),
                })
                if len(failures) >= 20:
                    break
        if len(failures) >= 20:
            break

    if failures:
        raise EssentialQCError(
            "Sobol 8-row block structure failed. First failures: "
            + json.dumps(failures[:5], ensure_ascii=False)
        )

    return {
        "passed": True,
        "blocks_checked": EXPECTED_BLOCKS,
        "rows_per_block": ROWS_PER_BLOCK,
        "maximum_absolute_hybrid_structure_difference": max_abs_diff,
    }


def build_full_mapping() -> pd.DataFrame:
    records = []
    for global_id in range(1, 4097):
        zero = global_id - 1
        block = zero // ROWS_PER_BLOCK + 1
        pos = zero % ROWS_PER_BLOCK

        if pos == 0:
            role = "First independent vector (A)"
            replaced = ""
        elif pos == 7:
            role = "Second independent vector (B)"
            replaced = ""
        else:
            role = "Single parameter replacement"
            replaced = PARAMETERS[pos - 1]

        records.append({
            "Global Simulation": global_id,
            "Sampling Block": block,
            "Row Position in Block": pos + 1,
            "Row Role": role,
            "Replaced Parameter": replaced,
            "Part": 1 if global_id <= 2048 else 2,
            "Local Simulation": global_id if global_id <= 2048 else global_id - 2048,
        })
    return pd.DataFrame(records)


def _find_column(columns: List[str], required_words: List[str]) -> Optional[str]:
    for c in columns:
        low = c.lower()
        if all(w.lower() in low for w in required_words):
            return c
    return None


def normalize_role(value: str) -> Optional[str]:
    s = str(value).strip().lower()
    if "first" in s and "independent" in s:
        return "A"
    if "second" in s and "independent" in s:
        return "B"
    if "single" in s and "replacement" in s:
        return "H"
    if s in {"a", "first"}:
        return "A"
    if s in {"b", "second"}:
        return "B"
    if "hybrid" in s:
        return "H"
    return None


def validate_provided_row_map(path: Path, derived_mapping: pd.DataFrame) -> Dict:
    """
    Accepts:
    - a 2048-row Part One map,
    - a 2048-row Extension/Part Two map,
    - or a 4096-row full map.

    Coverage is inferred from global simulation IDs and/or block numbers.
    """
    df = pd.read_csv(path, sep="\t")
    cols = list(df.columns)

    sim_col = (
        _find_column(cols, ["global", "simulation"])
        or _find_column(cols, ["simulation"])
        or _find_column(cols, ["local", "simulation"])
    )
    block_col = _find_column(cols, ["block"])
    role_col = _find_column(cols, ["role"])
    repl_col = _find_column(cols, ["replaced"])

    result = {
        "rows_in_provided_map": len(df),
        "coverage": None,
        "simulation_column": sim_col,
        "block_column": block_col,
        "role_column": role_col,
        "replaced_parameter_column": repl_col,
        "missing_half_mapping_constructed_from_verified_design": False,
        "checks": {},
        "warnings": [],
    }

    if len(df) not in {2048, 4096}:
        raise EssentialQCError(
            f"{path.name} has {len(df)} rows; expected 2048 or 4096."
        )

    if len(df) == 4096:
        target = derived_mapping.reset_index(drop=True)
        result["coverage"] = "Full 4096 rows"
    else:
        inferred_half = None

        if sim_col:
            sim_num = pd.to_numeric(df[sim_col], errors="coerce")
            if sim_num.notna().all():
                observed_ids = sim_num.astype(int).to_numpy()

                if np.array_equal(observed_ids, np.arange(2049, 4097)):
                    inferred_half = 2
                elif np.array_equal(observed_ids, np.arange(1, 2049)):
                    if block_col:
                        blocks = pd.to_numeric(df[block_col], errors="coerce")
                        if blocks.notna().all():
                            observed_blocks = blocks.astype(int).to_numpy()
                            if np.array_equal(
                                observed_blocks,
                                np.repeat(np.arange(1, 257), 8)
                            ):
                                inferred_half = 1
                            elif np.array_equal(
                                observed_blocks,
                                np.repeat(np.arange(257, 513), 8)
                            ):
                                inferred_half = 2

        if inferred_half is None and block_col:
            blocks = pd.to_numeric(df[block_col], errors="coerce")
            if blocks.notna().all():
                observed_blocks = blocks.astype(int).to_numpy()
                if np.array_equal(
                    observed_blocks,
                    np.repeat(np.arange(1, 257), 8)
                ):
                    inferred_half = 1
                elif np.array_equal(
                    observed_blocks,
                    np.repeat(np.arange(257, 513), 8)
                ):
                    inferred_half = 2

        if inferred_half is None:
            inferred_half = 2 if "extension" in path.name.lower() else 1
            result["warnings"].append(
                "Coverage half could not be proven from IDs/block numbers alone; "
                "filename was used as a final coverage hint."
            )

        if inferred_half == 1:
            target = derived_mapping.iloc[:2048].reset_index(drop=True)
            result["coverage"] = "Part One only (2048 rows)"
        else:
            target = derived_mapping.iloc[2048:].reset_index(drop=True)
            result["coverage"] = "Part Two / Extension only (2048 rows)"

        result["missing_half_mapping_constructed_from_verified_design"] = True

    if sim_col:
        sim = pd.to_numeric(df[sim_col], errors="coerce")
        if sim.isna().any():
            raise EssentialQCError(
                "Simulation row map contains nonnumeric simulation IDs."
            )

        observed = sim.astype(int).to_numpy()
        expected_local = target["Local Simulation"].to_numpy(dtype=int)
        expected_global = target["Global Simulation"].to_numpy(dtype=int)

        sim_match = (
            np.array_equal(observed, expected_global)
            or np.array_equal(observed, expected_local)
        )
        result["checks"]["simulation_sequence_matches"] = bool(sim_match)

        if not sim_match:
            raise EssentialQCError(
                "Provided row-map simulation sequence does not match "
                "the inferred design half."
            )
    else:
        result["warnings"].append(
            "No simulation-ID column could be identified in row map."
        )

    if block_col:
        obs = pd.to_numeric(df[block_col], errors="coerce")
        if obs.isna().any():
            raise EssentialQCError(
                "Simulation row map contains nonnumeric block numbers."
            )
        exp = target["Sampling Block"].to_numpy(dtype=int)
        ok = np.array_equal(obs.astype(int).to_numpy(), exp)
        result["checks"]["block_numbers_match"] = bool(ok)

        if not ok:
            raise EssentialQCError(
                "Provided row-map block numbering does not match "
                "the inferred design half."
            )
    else:
        result["warnings"].append(
            "No block column could be identified in row map."
        )

    if role_col:
        norm_obs = [normalize_role(x) for x in df[role_col]]
        norm_exp = [
            "A" if r.startswith("First") else
            "B" if r.startswith("Second") else
            "H"
            for r in target["Row Role"]
        ]
        identifiable = all(x is not None for x in norm_obs)
        result["checks"]["roles_identifiable"] = identifiable

        if identifiable:
            ok = norm_obs == norm_exp
            result["checks"]["row_roles_match"] = bool(ok)
            if not ok:
                raise EssentialQCError(
                    "Provided row-map row roles do not match design."
                )
        else:
            result["warnings"].append(
                "Some row-role labels could not be normalized; "
                "derived roles will be used."
            )
    else:
        result["warnings"].append(
            "No row-role column could be identified in row map."
        )

    if repl_col:
        obs = df[repl_col].fillna("").astype(str).str.strip().tolist()
        exp = target["Replaced Parameter"].fillna("").astype(str).str.strip().tolist()

        hybrid = [
            i for i, r in enumerate(target["Row Role"])
            if r == "Single parameter replacement"
        ]
        ok = all(obs[i] == exp[i] for i in hybrid)
        result["checks"]["replaced_parameter_order_matches"] = bool(ok)

        if not ok:
            raise EssentialQCError(
                "Provided row-map replacement-parameter order does not match design."
            )
    else:
        result["warnings"].append(
            "No replaced-parameter column could be identified; "
            "derived mapping will be used."
        )

    return result

def recursively_find_parameter_order(obj) -> Optional[List[str]]:
    if isinstance(obj, list):
        if len(obj) >= len(PARAMETERS):
            strings = [x for x in obj if isinstance(x, str)]
            if strings == PARAMETERS:
                return strings
        for item in obj:
            r = recursively_find_parameter_order(item)
            if r is not None:
                return r
    elif isinstance(obj, dict):
        for _, value in obj.items():
            r = recursively_find_parameter_order(value)
            if r is not None:
                return r
    return None


def validate_design_json(path: Path, sample1: pd.DataFrame, sample2: pd.DataFrame) -> Dict:
    raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    data = json.loads(raw_text)

    names_present = {p: (p in raw_text) for p in PARAMETERS}
    if not all(names_present.values()):
        missing = [p for p, ok in names_present.items() if not ok]
        raise EssentialQCError(
            f"Sensitivity_Design.json does not contain all six parameter names: {missing}"
        )

    exact_order = recursively_find_parameter_order(data)

    result = {
        "all_parameter_names_present": True,
        "exact_parameter_order_list_found": exact_order is not None,
        "parameter_order_from_design": exact_order,
        "sample_part_one_column_order": list(sample1.columns),
        "sample_part_two_column_order": list(sample2.columns),
        "sample_column_order_matches_expected": (
            list(sample1.columns) == PARAMETERS and list(sample2.columns) == PARAMETERS
        ),
        "note": (
            "The complete 512-block structure is verified numerically from the two sample files. "
            "The JSON is used as a machine-readable design reference; if it describes only the "
            "original 256-block stage, the extension mapping is reconstructed from the verified "
            "same 8-row block structure."
        ),
    }

    if not result["sample_column_order_matches_expected"]:
        raise EssentialQCError("Sample parameter column order does not match the study order.")

    if exact_order is not None and exact_order != PARAMETERS:
        raise EssentialQCError("Parameter order in design JSON conflicts with sample/study order.")

    return result


# ============================================================
# Raw export header inspection and part classification
# ============================================================

def inspect_export_header(path: Path) -> Dict:
    headers = read_tab_header(path)
    duplicates = pd.Index(headers)[pd.Index(headers).duplicated()].tolist()
    if duplicates:
        raise EssentialQCError(
            f"{path.name}: duplicate column names found, e.g. {duplicates[:5]}"
        )

    required_scalar = ["Simulation"] + PARAMETERS
    missing_scalar = [c for c in required_scalar if c not in headers]
    if missing_scalar:
        raise EssentialQCError(
            f"{path.name}: missing required scalar columns: {missing_scalar}"
        )

    time_cols_by_stock = {}
    time_indices_by_stock = {}
    all_time_cols = []

    for stock in STOCKS:
        pattern = re.compile(r"^T(\d+)\s+" + re.escape(stock) + r"$")
        matched = []
        for h in headers:
            m = pattern.match(h)
            if m:
                matched.append((int(m.group(1)), h))

        encountered_indices = [i for i, _ in matched]
        expected = list(range(1, EXPECTED_TIME_POINTS + 1))

        if encountered_indices != expected:
            raise EssentialQCError(
                f"{path.name}: time columns for '{stock}' are missing, duplicated, "
                f"or unordered. Found {len(encountered_indices)} points."
            )

        cols = [h for _, h in matched]
        time_cols_by_stock[stock] = cols
        time_indices_by_stock[stock] = encountered_indices
        all_time_cols.extend(cols)

    expected_total_columns = 1 + 6 + 4 * EXPECTED_TIME_POINTS
    if len(headers) != expected_total_columns:
        raise EssentialQCError(
            f"{path.name}: expected {expected_total_columns} columns, found {len(headers)}."
        )

    time_prefixed_parameters = []
    for p in PARAMETERS:
        rg = re.compile(r"^T\d+\s+" + re.escape(p) + r"$")
        time_prefixed_parameters.extend([h for h in headers if rg.match(h)])

    return {
        "column_count": len(headers),
        "expected_column_count": expected_total_columns,
        "time_columns_by_stock": time_cols_by_stock,
        "time_indices_by_stock": time_indices_by_stock,
        "time_prefixed_parameter_columns": time_prefixed_parameters,
        "parameter_constancy_check_mode": (
            "time_series_parameter_columns_available"
            if time_prefixed_parameters
            else "run_level_scalar_parameter_columns_only"
        ),
    }


def read_export_params(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", usecols=["Simulation"] + PARAMETERS)
    return df


def compare_param_table_to_sample(
    param_df: pd.DataFrame,
    expected_sample: pd.DataFrame,
) -> Tuple[bool, Dict]:
    result = {}
    if len(param_df) != len(expected_sample):
        return False, {"row_count_match": False}

    sim = pd.to_numeric(param_df["Simulation"], errors="coerce")
    if sim.isna().any():
        return False, {"nonnumeric_simulation_ids": True}

    expected_ids = np.arange(1, EXPECTED_ROWS_PER_PART + 1)
    sim_int = sim.astype(int).to_numpy()
    id_ok = np.array_equal(sim_int, expected_ids)

    all_ok = id_ok
    result["simulation_sequence_exact_1_to_2048"] = bool(id_ok)
    result["parameter_max_abs_differences"] = {}
    result["parameter_count_above_tolerance"] = {}

    for p in PARAMETERS:
        a = pd.to_numeric(param_df[p], errors="coerce").to_numpy(dtype=float)
        b = expected_sample[p].to_numpy(dtype=float)
        if not np.isfinite(a).all():
            all_ok = False
            result["parameter_max_abs_differences"][p] = None
            result["parameter_count_above_tolerance"][p] = int((~np.isfinite(a)).sum())
            continue
        diff = np.abs(a - b)
        above = ~numeric_close(a, b)
        result["parameter_max_abs_differences"][p] = float(np.max(diff))
        result["parameter_count_above_tolerance"][p] = int(np.sum(above))
        if np.any(above):
            all_ok = False

    return all_ok, result


def classify_base_parts(
    candidates: List[Path],
    sample1: pd.DataFrame,
    sample2: pd.DataFrame,
) -> Tuple[Dict[int, Path], Dict]:
    assignments = {}
    diagnostics = {}

    for path in candidates:
        params = read_export_params(path)
        ok1, d1 = compare_param_table_to_sample(params, sample1)
        ok2, d2 = compare_param_table_to_sample(params, sample2)

        diagnostics[path.name] = {
            "matches_part_one": ok1,
            "matches_part_two": ok2,
            "part_one_diagnostics": d1,
            "part_two_diagnostics": d2,
        }

        if ok1 and not ok2:
            if 1 in assignments:
                raise EssentialQCError("Both selected Base files match Part One.")
            assignments[1] = path
        elif ok2 and not ok1:
            if 2 in assignments:
                raise EssentialQCError("Both selected Base files match Part Two.")
            assignments[2] = path
        elif ok1 and ok2:
            raise EssentialQCError(
                f"{path.name}: ambiguous Base-part classification; matches both sample sets."
            )
        else:
            raise EssentialQCError(
                f"{path.name}: does not match either Base sample set."
            )

    if set(assignments) != {1, 2}:
        raise EssentialQCError("Could not identify one Base Part One and one Base Part Two.")

    return assignments, diagnostics


# ============================================================
# Export processing
# ============================================================

@dataclass
class ProcessedStatus:
    metrics: pd.DataFrame
    a_paths: Dict[str, np.ndarray]
    qc: Dict


def process_export_part(
    path: Path,
    expected_sample: pd.DataFrame,
    mapping_part: pd.DataFrame,
    status: str,
    part: int,
    collect_a_paths: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, List[np.ndarray]], Dict]:
    header_info = inspect_export_header(path)
    time_cols = header_info["time_columns_by_stock"]

    usecols = ["Simulation"] + PARAMETERS
    for stock in STOCKS:
        usecols.extend(time_cols[stock])

    row_count = 0
    sim_ids = []
    metrics_parts = []
    a_path_lists = {s: [] for s in STOCKS}

    param_max_diff = {p: 0.0 for p in PARAMETERS}
    param_above_tol = {p: 0 for p in PARAMETERS}
    nonfinite_params = {p: 0 for p in PARAMETERS}

    output_checks = {
        stock: {
            "nan_count": 0,
            "infinite_count": 0,
            "below_zero_beyond_tolerance_count": 0,
            "slightly_negative_within_tolerance_count": 0,
            "minimum": math.inf,
            "maximum": -math.inf,
            "initial_minimum": math.inf,
            "initial_maximum": -math.inf,
        }
        for stock in STOCKS
    }
    output_checks["Human Cognitive Evaluation Capability"]["above_100_beyond_tolerance_count"] = 0
    output_checks["Human Cognitive Evaluation Capability"]["slightly_above_100_within_tolerance_count"] = 0

    for chunk in pd.read_csv(
        path,
        sep="\t",
        usecols=usecols,
        chunksize=CHUNK_SIZE,
    ):
        n = len(chunk)
        start = row_count
        stop = row_count + n
        if stop > EXPECTED_ROWS_PER_PART:
            raise EssentialQCError(f"{path.name}: more than 2048 rows.")

        map_slice = mapping_part.iloc[start:stop].reset_index(drop=True)
        sample_slice = expected_sample.iloc[start:stop].reset_index(drop=True)

        sim = pd.to_numeric(chunk["Simulation"], errors="coerce")
        if sim.isna().any():
            raise EssentialQCError(f"{path.name}: nonnumeric/missing Simulation IDs.")
        sim_int = sim.astype(int).to_numpy()
        sim_ids.extend(sim_int.tolist())

        expected_local = map_slice["Local Simulation"].to_numpy(dtype=int)
        if not np.array_equal(sim_int, expected_local):
            raise EssentialQCError(
                f"{path.name}: Simulation IDs/order do not match exact local 1..2048 sequence."
            )

        param_arrays = {}
        for p in PARAMETERS:
            arr = pd.to_numeric(chunk[p], errors="coerce").to_numpy(dtype=float)
            param_arrays[p] = arr
            nonfinite_params[p] += int((~np.isfinite(arr)).sum())

            exp = sample_slice[p].to_numpy(dtype=float)
            finite_pair = np.isfinite(arr) & np.isfinite(exp)
            if finite_pair.any():
                d = np.abs(arr[finite_pair] - exp[finite_pair])
                param_max_diff[p] = max(param_max_diff[p], float(np.max(d)))
            bad = ~numeric_close(arr, exp)
            param_above_tol[p] += int(np.sum(bad))

        arrays = {}
        for stock in STOCKS:
            arr = chunk[time_cols[stock]].to_numpy(dtype=float)
            arrays[stock] = arr

            nan_count = int(np.isnan(arr).sum())
            inf_count = int(np.isinf(arr).sum())
            output_checks[stock]["nan_count"] += nan_count
            output_checks[stock]["infinite_count"] += inf_count

            finite = arr[np.isfinite(arr)]
            if finite.size:
                output_checks[stock]["minimum"] = min(
                    output_checks[stock]["minimum"], float(np.min(finite))
                )
                output_checks[stock]["maximum"] = max(
                    output_checks[stock]["maximum"], float(np.max(finite))
                )

                below = finite < -BOUND_ATOL
                slight_neg = (finite < 0) & (finite >= -BOUND_ATOL)
                output_checks[stock]["below_zero_beyond_tolerance_count"] += int(np.sum(below))
                output_checks[stock]["slightly_negative_within_tolerance_count"] += int(np.sum(slight_neg))

            init = arr[:, 0]
            init_f = init[np.isfinite(init)]
            if init_f.size:
                output_checks[stock]["initial_minimum"] = min(
                    output_checks[stock]["initial_minimum"], float(np.min(init_f))
                )
                output_checks[stock]["initial_maximum"] = max(
                    output_checks[stock]["initial_maximum"], float(np.max(init_f))
                )

            if stock == "Human Cognitive Evaluation Capability":
                finite_h = finite
                above = finite_h > 100 + BOUND_ATOL
                slight_above = (finite_h > 100) & (finite_h <= 100 + BOUND_ATOL)
                output_checks[stock]["above_100_beyond_tolerance_count"] += int(np.sum(above))
                output_checks[stock]["slightly_above_100_within_tolerance_count"] += int(np.sum(slight_above))

        pool = arrays["Unresolved Candidate Pool"]
        human = arrays["Human Cognitive Evaluation Capability"]
        knowledge = arrays["Validated Organizational Knowledge Base"]
        innovation = arrays["Active Innovation Portfolio"]

        metric_chunk = pd.DataFrame({
            "Global Simulation": map_slice["Global Simulation"].to_numpy(dtype=int),
            "Local Simulation": map_slice["Local Simulation"].to_numpy(dtype=int),
            "Part": part,
            "Sampling Block": map_slice["Sampling Block"].to_numpy(dtype=int),
            "Row Position in Block": map_slice["Row Position in Block"].to_numpy(dtype=int),
            "Row Role": map_slice["Row Role"].to_numpy(),
            "Replaced Parameter": map_slice["Replaced Parameter"].to_numpy(),
            "Status": status,

            PARAMETERS[0]: param_arrays[PARAMETERS[0]],
            PARAMETERS[1]: param_arrays[PARAMETERS[1]],
            PARAMETERS[2]: param_arrays[PARAMETERS[2]],
            PARAMETERS[3]: param_arrays[PARAMETERS[3]],
            PARAMETERS[4]: param_arrays[PARAMETERS[4]],
            PARAMETERS[5]: param_arrays[PARAMETERS[5]],

            "Unresolved Candidate Pool - Time Average":
                np.trapezoid(pool, x=TIME, axis=1) / (END_MONTH - START_MONTH),

            "Human Cognitive Evaluation Capability - Month 60":
                human[:, -1],

            "Validated Organizational Knowledge Base - Month 60":
                knowledge[:, -1],

            "Active Innovation Portfolio - Month 60":
                innovation[:, -1],

            "Unresolved Candidate Pool - Month 60":
                pool[:, -1],

            "Unresolved Candidate Pool - Maximum":
                np.max(pool, axis=1),

            "Human Cognitive Evaluation Capability - Minimum":
                np.min(human, axis=1),

            "Validated Organizational Knowledge Base - Change from Initial":
                knowledge[:, -1] - knowledge[:, 0],

            "Active Innovation Portfolio - Time Average":
                np.trapezoid(innovation, x=TIME, axis=1) / (END_MONTH - START_MONTH),
        })
        metrics_parts.append(metric_chunk)

        if collect_a_paths:
            a_mask = map_slice["Row Role"].eq("First independent vector (A)").to_numpy()
            if np.any(a_mask):
                for stock in STOCKS:
                    a_path_lists[stock].append(arrays[stock][a_mask])

        row_count = stop

    if row_count != EXPECTED_ROWS_PER_PART:
        raise EssentialQCError(
            f"{path.name}: expected 2048 rows, found {row_count}."
        )

    unique_ids = len(set(sim_ids))
    if unique_ids != EXPECTED_ROWS_PER_PART:
        raise EssentialQCError(
            f"{path.name}: duplicate/missing Simulation IDs; unique={unique_ids}."
        )

    if any(nonfinite_params[p] > 0 for p in PARAMETERS):
        raise EssentialQCError(f"{path.name}: non-finite parameter values found.")

    if any(param_above_tol[p] > 0 for p in PARAMETERS):
        bad = {p: param_above_tol[p] for p in PARAMETERS if param_above_tol[p] > 0}
        raise EssentialQCError(
            f"{path.name}: parameter values do not match expected sample file: {bad}"
        )

    for stock in STOCKS:
        sc = output_checks[stock]
        if sc["nan_count"] > 0 or sc["infinite_count"] > 0:
            raise EssentialQCError(
                f"{path.name}: non-finite values found in {stock}."
            )
        if sc["below_zero_beyond_tolerance_count"] > 0:
            raise EssentialQCError(
                f"{path.name}: negative stock values beyond numerical tolerance in {stock}."
            )

    hc = output_checks["Human Cognitive Evaluation Capability"]
    if hc["above_100_beyond_tolerance_count"] > 0:
        raise EssentialQCError(
            f"{path.name}: Human Cognitive Evaluation Capability exceeds 100 "
            f"beyond numerical tolerance."
        )

    metrics_df = pd.concat(metrics_parts, ignore_index=True)

    qc = {
        "file": str(path),
        "rows": row_count,
        "unique_local_simulation_ids": unique_ids,
        "columns": header_info["column_count"],
        "time_points_per_stock": EXPECTED_TIME_POINTS,
        "parameter_constancy_assessment": (
            "The six uncertain parameters are exported as one run-level scalar column per "
            "simulation, not as T1..T1921 series. Their values were matched to the fixed sample "
            "row for every run. Direct within-run time-series constancy is therefore not "
            "independently observable from this export format."
        ),
        "parameter_max_abs_difference_vs_sample": param_max_diff,
        "parameter_count_above_tolerance": param_above_tol,
        "output_checks": output_checks,
        "header_check": {
            "expected_columns": 7691,
            "actual_columns": header_info["column_count"],
            "time_grid": {
                "T1_month": 0.0,
                "T1921_month": 60.0,
                "save_interval_month": SAVE_INTERVAL_MONTH,
                "time_points": EXPECTED_TIME_POINTS,
            },
        },
    }

    return metrics_df, a_path_lists, qc


def process_status(
    status: str,
    part_paths: Dict[int, Path],
    sample1: pd.DataFrame,
    sample2: pd.DataFrame,
    full_mapping: pd.DataFrame,
) -> ProcessedStatus:
    metrics_all = []
    a_lists_total = {s: [] for s in STOCKS}
    qc_parts = {}

    for part in [1, 2]:
        mapping_part = full_mapping[full_mapping["Part"] == part].reset_index(drop=True)
        sample = sample1 if part == 1 else sample2

        metrics, a_lists, qc = process_export_part(
            part_paths[part],
            sample,
            mapping_part,
            status,
            part,
            collect_a_paths=True,
        )
        metrics_all.append(metrics)
        qc_parts[f"part_{part}"] = qc

        for stock in STOCKS:
            a_lists_total[stock].extend(a_lists[stock])

    combined = pd.concat(metrics_all, ignore_index=True)

    if len(combined) != 4096:
        raise EssentialQCError(f"{status}: combined metrics rows != 4096.")

    if combined["Global Simulation"].tolist() != list(range(1, 4097)):
        raise EssentialQCError(
            f"{status}: combined Global Simulation sequence is not exact 1..4096."
        )

    a_paths = {}
    for stock in STOCKS:
        if a_lists_total[stock]:
            a_paths[stock] = np.vstack(a_lists_total[stock])
        else:
            a_paths[stock] = np.empty((0, EXPECTED_TIME_POINTS))

        if a_paths[stock].shape != (512, EXPECTED_TIME_POINTS):
            raise EssentialQCError(
                f"{status}: expected A-matrix trajectories 512x1921 for {stock}, "
                f"found {a_paths[stock].shape}."
            )

    return ProcessedStatus(
        metrics=combined,
        a_paths=a_paths,
        qc={"parts": qc_parts},
    )


# ============================================================
# Cross-status QC
# ============================================================

def validate_initial_values(status_data: Dict[str, ProcessedStatus]) -> Dict:
    # Use Base Part One T1 min/max from QC as reference because metrics table does not store T1.
    base_qc = status_data["Base"].qc["parts"]["part_1"]["output_checks"]
    reference = {}
    result = {"reference_from_base_part_one": {}, "by_status": {}}

    for stock in STOCKS:
        bmin = base_qc[stock]["initial_minimum"]
        bmax = base_qc[stock]["initial_maximum"]
        if not np.isclose(bmin, bmax, atol=STATE_EQUAL_ATOL, rtol=STATE_EQUAL_RTOL):
            raise EssentialQCError(
                f"Base initial value for {stock} varies across runs: {bmin}..{bmax}"
            )
        ref = 0.5 * (bmin + bmax)
        reference[stock] = ref
        result["reference_from_base_part_one"][stock] = ref

    for status, data in status_data.items():
        status_result = {}
        for part in [1, 2]:
            part_checks = data.qc["parts"][f"part_{part}"]["output_checks"]
            part_result = {}
            for stock in STOCKS:
                vmin = part_checks[stock]["initial_minimum"]
                vmax = part_checks[stock]["initial_maximum"]
                ref = reference[stock]
                pass_min = np.isclose(vmin, ref, atol=STATE_EQUAL_ATOL, rtol=STATE_EQUAL_RTOL)
                pass_max = np.isclose(vmax, ref, atol=STATE_EQUAL_ATOL, rtol=STATE_EQUAL_RTOL)
                ok = bool(pass_min and pass_max)
                part_result[stock] = {
                    "initial_minimum": vmin,
                    "initial_maximum": vmax,
                    "base_reference": ref,
                    "passed": ok,
                }
                if not ok:
                    raise EssentialQCError(
                        f"Initial value mismatch: status={status}, part={part}, stock={stock}."
                    )
            status_result[f"part_{part}"] = part_result
        result["by_status"][status] = status_result

    return result


def validate_policy_vs_base_parameters(status_data: Dict[str, ProcessedStatus]) -> Dict:
    base = status_data["Base"].metrics.sort_values("Global Simulation").reset_index(drop=True)
    result = {}

    for policy in POLICIES:
        pol = status_data[policy].metrics.sort_values("Global Simulation").reset_index(drop=True)
        policy_result = {}

        if not np.array_equal(
            base["Global Simulation"].to_numpy(),
            pol["Global Simulation"].to_numpy(),
        ):
            raise EssentialQCError(f"{policy}: Global Simulation IDs do not pair with Base.")

        for p in PARAMETERS:
            a = base[p].to_numpy(dtype=float)
            b = pol[p].to_numpy(dtype=float)
            diff = np.abs(a - b)
            bad = ~numeric_close(a, b)
            policy_result[p] = {
                "maximum_absolute_difference": float(np.max(diff)),
                "count_above_tolerance": int(np.sum(bad)),
            }
            if np.any(bad):
                raise EssentialQCError(
                    f"{policy}: paired parameter mismatch vs Base for {p}."
                )
        result[policy] = policy_result

    return result


# ============================================================
# Paired comparisons and descriptive summaries
# ============================================================

def build_paired_comparisons(
    status_data: Dict[str, ProcessedStatus]
) -> pd.DataFrame:
    base = (
        status_data["Base"].metrics
        .sort_values("Global Simulation")
        .reset_index(drop=True)
    )

    records = []

    identity_cols = [
        "Global Simulation",
        "Sampling Block",
        "Row Position in Block",
        "Row Role",
        "Replaced Parameter",
    ]

    for policy in POLICIES:
        pol = (
            status_data[policy].metrics
            .sort_values("Global Simulation")
            .reset_index(drop=True)
        )

        for i in range(4096):
            row = {
                "Global Simulation": int(base.at[i, "Global Simulation"]),
                "Sampling Block": int(base.at[i, "Sampling Block"]),
                "Row Position in Block": int(base.at[i, "Row Position in Block"]),
                "Row Role": base.at[i, "Row Role"],
                "Replaced Parameter": base.at[i, "Replaced Parameter"],
                "Policy": policy,
            }

            for p in PARAMETERS:
                row[p] = float(base.at[i, p])

            for metric in PRIMARY_METRICS:
                b = float(base.at[i, metric])
                q = float(pol.at[i, metric])
                direction = improvement_direction(metric)
                improvement = (q - b) if direction == +1 else (b - q)

                tol = EFFECT_ATOL + EFFECT_RTOL * abs(b)
                if improvement > tol:
                    classification = "Improved"
                elif improvement < -tol:
                    classification = "Declined"
                else:
                    classification = "Negligible"

                if abs(b) <= RELATIVE_DENOM_ATOL:
                    relative = np.nan
                    relative_valid = False
                else:
                    relative = improvement / abs(b) * 100.0
                    relative_valid = True

                row[f"Base | {metric}"] = b
                row[f"Policy | {metric}"] = q
                row[f"Absolute Improvement | {metric}"] = improvement
                row[f"Relative Improvement Percent | {metric}"] = relative
                row[f"Relative Improvement Valid | {metric}"] = relative_valid
                row[f"Numerical Classification | {metric}"] = classification
                row[f"Numerical Negligible Tolerance | {metric}"] = tol

            records.append(row)

    return pd.DataFrame.from_records(records)


def subset_mask(df: pd.DataFrame, subset: str) -> np.ndarray:
    if subset == "A_512":
        return df["Row Role"].eq("First independent vector (A)").to_numpy()
    if subset == "B_512":
        return df["Row Role"].eq("Second independent vector (B)").to_numpy()
    if subset == "All_4096_Supplementary":
        return np.ones(len(df), dtype=bool)
    raise ValueError(subset)


def summarize_robustness(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    subsets = ["A_512", "B_512", "All_4096_Supplementary"]

    for policy in POLICIES:
        p = paired[paired["Policy"] == policy].reset_index(drop=True)

        for subset in subsets:
            mask = subset_mask(p, subset)
            d = p.loc[mask].copy()

            for metric in PRIMARY_METRICS:
                imp_col = f"Absolute Improvement | {metric}"
                rel_valid_col = f"Relative Improvement Valid | {metric}"
                cls_col = f"Numerical Classification | {metric}"

                vals = pd.to_numeric(d[imp_col], errors="coerce").to_numpy(dtype=float)
                finite = np.isfinite(vals)
                valid_vals = vals[finite]

                cls = d.loc[finite, cls_col]
                n = len(valid_vals)

                if n == 0:
                    stats = [np.nan] * 5
                    improved = negligible = declined = np.nan
                else:
                    stats = np.percentile(valid_vals, [5, 25, 50, 75, 95])
                    improved = 100.0 * (cls == "Improved").sum() / n
                    negligible = 100.0 * (cls == "Negligible").sum() / n
                    declined = 100.0 * (cls == "Declined").sum() / n

                rel_invalid = int((~d[rel_valid_col].astype(bool)).sum())

                rows.append({
                    "Policy": policy,
                    "Metric": metric,
                    "Subset": subset,
                    "Valid N": n,
                    "Median Improvement": stats[2],
                    "P05 Improvement": stats[0],
                    "P25 Improvement": stats[1],
                    "P75 Improvement": stats[3],
                    "P95 Improvement": stats[4],
                    "Improved Share Percent": improved,
                    "Negligible Share Percent": negligible,
                    "Declined Share Percent": declined,
                    "Relative Improvement Invalid N": rel_invalid,
                    "Effect Numerical ATOL": EFFECT_ATOL,
                    "Effect Numerical RTOL": EFFECT_RTOL,
                    "Relative Denominator ATOL": RELATIVE_DENOM_ATOL,
                })

    return pd.DataFrame(rows)


def summarize_tradeoffs(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    subsets = ["A_512", "B_512", "All_4096_Supplementary"]

    for policy in POLICIES:
        p = paired[paired["Policy"] == policy].reset_index(drop=True)

        for subset in subsets:
            mask = subset_mask(p, subset)
            d = p.loc[mask].copy()

            class_matrix = np.column_stack([
                d[f"Numerical Classification | {m}"].to_numpy()
                for m in PRIMARY_METRICS
            ])

            better = (class_matrix == "Improved").sum(axis=1)
            worse = (class_matrix == "Declined").sum(axis=1)

            noninferior_better = (worse == 0) & (better >= 1)
            tradeoff = (better >= 1) & (worse >= 1)
            no_better_worse = (better == 0) & (worse >= 1)
            all_negligible = (better == 0) & (worse == 0)

            n = len(d)

            rows.append({
                "Policy": policy,
                "Subset": subset,
                "Valid N": n,

                "No Metric Worse and At Least One Better N":
                    int(noninferior_better.sum()),
                "No Metric Worse and At Least One Better Share Percent":
                    100.0 * noninferior_better.mean(),

                "Tradeoff Better and Worse N":
                    int(tradeoff.sum()),
                "Tradeoff Better and Worse Share Percent":
                    100.0 * tradeoff.mean(),

                "No Metric Better and At Least One Worse N":
                    int(no_better_worse.sum()),
                "No Metric Better and At Least One Worse Share Percent":
                    100.0 * no_better_worse.mean(),

                "All Four Metrics Numerically Negligible N":
                    int(all_negligible.sum()),
                "All Four Metrics Numerically Negligible Share Percent":
                    100.0 * all_negligible.mean(),
            })

    return pd.DataFrame(rows)


# ============================================================
# Figures
# ============================================================

def prettify_policy(name: str) -> str:
    return {
        "Policy_Adaptive_Admission_Control": "Adaptive Admission Control",
        "Policy_Protected_Evaluation": "Protected Evaluation",
        "Policy_Additional_Training_Time": "Additional Training Time",
    }.get(name, name)


def create_figures(
    status_data: Dict[str, ProcessedStatus],
    paired: pd.DataFrame,
    robustness: pd.DataFrame,
    figures_dir: Path,
) -> List[Path]:
    ensure_dir(figures_dir)
    created = []

    status_order = ["Base"] + POLICIES
    status_labels = ["Base"] + [prettify_policy(p) for p in POLICIES]

    # Figure 1: median A-matrix trajectories
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes = axes.flatten()

    for ax, stock in zip(axes, STOCKS):
        for status, label in zip(status_order, status_labels):
            med = np.median(status_data[status].a_paths[stock], axis=0)
            ax.plot(TIME, med, label=label, linewidth=1.5)
        ax.set_title(stock)
        ax.set_xlabel("Month")
        ax.set_ylabel(stock)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.suptitle("Median trajectories on the 512 A-matrix vectors")
    p = figures_dir / "Figure_1_Median_Trajectories_A.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p)

    # Figure 2: paired improvement distributions on A vectors
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes = axes.flatten()

    for ax, metric in zip(axes, PRIMARY_METRICS):
        data = []
        labels = []
        for policy in POLICIES:
            d = paired[
                (paired["Policy"] == policy)
                & (paired["Row Role"] == "First independent vector (A)")
            ][f"Absolute Improvement | {metric}"].to_numpy(dtype=float)
            data.append(d)
            labels.append(prettify_policy(policy))

        ax.boxplot(data, tick_labels=labels, showfliers=False)
        ax.axhline(0.0, linewidth=1.0)
        ax.set_title(metric)
        ax.set_ylabel("Paired absolute improvement")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Paired policy improvement distributions on the 512 A-matrix vectors")
    p = figures_dir / "Figure_2_Paired_Improvement_Distributions_A.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p)

    # Figure 3: heatmap of improved/negligible/declined shares on A vectors
    a = robustness[robustness["Subset"] == "A_512"].copy()
    rows = []
    labels = []
    for policy in POLICIES:
        for metric in PRIMARY_METRICS:
            r = a[(a["Policy"] == policy) & (a["Metric"] == metric)].iloc[0]
            rows.append([
                r["Improved Share Percent"],
                r["Negligible Share Percent"],
                r["Declined Share Percent"],
            ])
            labels.append(
                prettify_policy(policy) + " | " +
                metric.replace(" - Time Average", " (time avg)")
                      .replace(" - Month 60", " (month 60)")
            )

    arr = np.array(rows, dtype=float)
    fig, ax = plt.subplots(figsize=(10, 10), constrained_layout=True)
    im = ax.imshow(arr, aspect="auto")
    ax.set_xticks([0, 1, 2], labels=["Improved", "Negligible", "Declined"])
    ax.set_yticks(np.arange(len(labels)), labels=labels)

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:.1f}%", ha="center", va="center")

    fig.colorbar(im, ax=ax, label="Share (%)")
    ax.set_title("Outcome shares on the 512 A-matrix vectors")
    p = figures_dir / "Figure_3_Outcome_Shares_A.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p)

    # Supplementary percentile-band figures: one stock per figure, four status panels.
    for stock in STOCKS:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
        axes = axes.flatten()

        for ax, status, label in zip(axes, status_order, status_labels):
            arr_s = status_data[status].a_paths[stock]
            p05, p25, med, p75, p95 = np.percentile(
                arr_s, [5, 25, 50, 75, 95], axis=0
            )
            line = ax.plot(TIME, med, label="Median", linewidth=1.5)[0]
            color = line.get_color()
            ax.fill_between(TIME, p05, p95, color=color, alpha=0.12, label="P05-P95")
            ax.fill_between(TIME, p25, p75, color=color, alpha=0.22, label="P25-P75")
            ax.set_title(label)
            ax.set_xlabel("Month")
            ax.set_ylabel(stock)
            ax.grid(True, alpha=0.25)

        handles, labels2 = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels2, loc="lower center", ncol=3)
        fig.suptitle(f"Supplementary percentile bands: {stock} (A-matrix vectors)")
        safe = re.sub(r"[^A-Za-z0-9]+", "_", stock).strip("_")
        p = figures_dir / f"Supplementary_Bands_{safe}.png"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        plt.close(fig)
        created.append(p)

    return created


# ============================================================
# Persian Word report helpers
# ============================================================

def set_cell_text(cell, text: str, rtl: bool = True, bold: bool = False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if rtl else WD_ALIGN_PARAGRAPH.LEFT
    if rtl:
        set_paragraph_rtl(p)
    run = p.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(9)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_paragraph_rtl(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    bidi = pPr.find(qn("w:bidi"))
    if bidi is None:
        bidi = OxmlElement("w:bidi")
        pPr.append(bidi)


def add_rtl_paragraph(doc: Document, text: str, bold: bool = False, style=None):
    p = doc.add_paragraph(style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_paragraph_rtl(p)
    r = p.add_run(text)
    r.bold = bold
    r.font.name = "Arial"
    r.font.size = Pt(10.5)
    return p


def add_heading_fa(doc: Document, text: str, level: int = 1):
    p = doc.add_heading("", level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_paragraph_rtl(p)
    r = p.add_run(text)
    r.font.name = "Arial"
    return p


def add_dataframe_table(
    doc: Document,
    df: pd.DataFrame,
    columns: List[str],
    headers_fa: List[str],
    formats: Optional[Dict[str, str]] = None,
):
    formats = formats or {}
    table = doc.add_table(rows=1, cols=len(columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for j, h in enumerate(headers_fa):
        set_cell_text(table.rows[0].cells[j], h, rtl=True, bold=True)

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for j, c in enumerate(columns):
            v = row[c]
            if pd.isna(v):
                text = "NA"
            elif c in formats:
                text = formats[c].format(v)
            elif isinstance(v, (float, np.floating)):
                text = f"{float(v):.4f}"
            else:
                text = str(v)
            set_cell_text(cells[j], text, rtl=True, bold=False)

    doc.add_paragraph()


def write_report(
    out_path: Path,
    qc_report: Dict,
    robustness: pd.DataFrame,
    tradeoffs: pd.DataFrame,
    figures: List[Path],
    output_files: List[str],
):
    doc = Document()

    # Margins
    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.65)
        section.right_margin = Inches(0.65)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_rtl(title)
    run = title.add_run("گزارش تحلیل آماری زوجی و پایداری سیاست‌ها تحت عدم‌قطعیت")
    run.bold = True
    run.font.size = Pt(16)
    run.font.name = "Arial"

    add_rtl_paragraph(
        doc,
        "این گزارش مربوط به فاز تحلیل آماری پس از اجرای سیاست‌ها در ونسیم است. "
        "در این مرحله هیچ تغییری در مدل، کالیبراسیون، بازشبیه‌سازی یا یادگیری ماشین انجام نشده است."
    )

    add_heading_fa(doc, "۱. نتیجه کنترل کیفیت", 1)
    add_rtl_paragraph(
        doc,
        f"وضعیت کلی کنترل کیفیت: {qc_report.get('overall_status', 'UNKNOWN')}. "
        "مقایسه نهایی فقط در صورتی انجام شده است که کنترل‌های ضروری عبور کرده باشند."
    )
    add_rtl_paragraph(
        doc,
        "تلورانس تطبیق پارامترها: atol = 1e-6 و rtol = 1e-9. "
        "تلورانس برابری مقادیر اولیه: atol = 1e-6 و rtol = 1e-9. "
        "آستانه «تفاوت ناچیز» فقط برای دقت عددی فایل است "
        "(atol = 1e-6 و rtol = 1e-9) و آستانه اهمیت مدیریتی محسوب نمی‌شود."
    )

    add_heading_fa(doc, "۲. روش محاسبه", 1)
    add_rtl_paragraph(
        doc,
        "برای هر وضعیت ۴۰۹۶ اجرای شبیه‌سازی در دو بخش ۲۰۴۸‌اجرایی پردازش شد. "
        "هر اجرای سیاست فقط با اجرای پایه دارای همان شش مقدار پارامتر نامطمئن مقایسه شد. "
        "شماره اجرای بخش دوم به شناسه سراسری ۲۰۴۹ تا ۴۰۹۶ نگاشت شد."
    )
    add_rtl_paragraph(
        doc,
        "شاخص اصلی صف، میانگین زمانی Unresolved Candidate Pool از ماه صفر تا ۶۰ است "
        "که با انتگرال‌گیری ذوزنقه‌ای از کل مسیر و تقسیم بر ۶۰ محاسبه شد. "
        "برای سه پیامد دیگر مقدار ماه ۶۰ استفاده شد. "
        "تعریف بهبود به‌گونه‌ای انجام شد که مقدار مثبت همواره نشان‌دهنده عملکرد بهتر سیاست باشد."
    )
    add_rtl_paragraph(
        doc,
        "به دلیل وابستگی ساختاری ردیف‌های طراحی سوبول، خلاصه‌های اصلی روی ۵۱۲ بردار ماتریس اول (A) "
        "و به‌طور مستقل روی ۵۱۲ بردار ماتریس دوم (B) محاسبه شدند. "
        "۴۰۹۶ ردیف فقط به‌عنوان خلاصه تکمیلی طراحی گزارش شده‌اند و فاصله اطمینان دوجمله‌ای، "
        "بوت‌استرپ ساده یا آزمون استقلال روی آن‌ها اجرا نشده است."
    )

    add_heading_fa(doc, "۳. خلاصه نتایج بر مبنای ماتریس اول (A)", 1)

    a = robustness[robustness["Subset"] == "A_512"].copy()
    for policy in POLICIES:
        add_heading_fa(doc, prettify_policy(policy), 2)
        sub = a[a["Policy"] == policy].copy()

        add_dataframe_table(
            doc,
            sub,
            columns=[
                "Metric",
                "Median Improvement",
                "P05 Improvement",
                "P25 Improvement",
                "P75 Improvement",
                "P95 Improvement",
                "Improved Share Percent",
                "Negligible Share Percent",
                "Declined Share Percent",
            ],
            headers_fa=[
                "شاخص",
                "میانه بهبود",
                "صدک ۵",
                "صدک ۲۵",
                "صدک ۷۵",
                "صدک ۹۵",
                "سهم بهبود (%)",
                "سهم ناچیز (%)",
                "سهم افت (%)",
            ],
            formats={
                "Median Improvement": "{:.4f}",
                "P05 Improvement": "{:.4f}",
                "P25 Improvement": "{:.4f}",
                "P75 Improvement": "{:.4f}",
                "P95 Improvement": "{:.4f}",
                "Improved Share Percent": "{:.1f}",
                "Negligible Share Percent": "{:.1f}",
                "Declined Share Percent": "{:.1f}",
            },
        )

        t = tradeoffs[
            (tradeoffs["Policy"] == policy) &
            (tradeoffs["Subset"] == "A_512")
        ].iloc[0]
        add_rtl_paragraph(
            doc,
            f"در ۵۱۲ بردار A، سهم شرایطی که هیچ‌کدام از چهار معیار بدتر نشده و دست‌کم یکی بهتر شده "
            f"{t['No Metric Worse and At Least One Better Share Percent']:.1f}٪ است. "
            f"سهم شرایط دارای trade-off (حداقل یک بهبود و حداقل یک افت) "
            f"{t['Tradeoff Better and Worse Share Percent']:.1f}٪ است. "
            f"سهم شرایطی که هیچ معیار بهتر نشده و دست‌کم یکی بدتر شده "
            f"{t['No Metric Better and At Least One Worse Share Percent']:.1f}٪ است."
        )

    add_heading_fa(doc, "۴. توافق و اختلاف بین ماتریس اول و دوم", 1)
    rows = []
    for policy in POLICIES:
        for metric in PRIMARY_METRICS:
            ra = robustness[
                (robustness["Policy"] == policy) &
                (robustness["Metric"] == metric) &
                (robustness["Subset"] == "A_512")
            ].iloc[0]
            rb = robustness[
                (robustness["Policy"] == policy) &
                (robustness["Metric"] == metric) &
                (robustness["Subset"] == "B_512")
            ].iloc[0]

            rows.append({
                "Policy": prettify_policy(policy),
                "Metric": metric,
                "A Median": ra["Median Improvement"],
                "B Median": rb["Median Improvement"],
                "A Improved Share": ra["Improved Share Percent"],
                "B Improved Share": rb["Improved Share Percent"],
                "Median Sign Same": sign_label(ra["Median Improvement"]) == sign_label(rb["Median Improvement"]),
            })

    agree_df = pd.DataFrame(rows)
    add_dataframe_table(
        doc,
        agree_df,
        columns=[
            "Policy",
            "Metric",
            "A Median",
            "B Median",
            "A Improved Share",
            "B Improved Share",
            "Median Sign Same",
        ],
        headers_fa=[
            "سیاست",
            "شاخص",
            "میانه A",
            "میانه B",
            "سهم بهبود A (%)",
            "سهم بهبود B (%)",
            "علامت میانه یکسان؟",
        ],
        formats={
            "A Median": "{:.4f}",
            "B Median": "{:.4f}",
            "A Improved Share": "{:.1f}",
            "B Improved Share": "{:.1f}",
        },
    )
    add_rtl_paragraph(
        doc,
        "این جدول به‌جای تحمیل یک معیار دلخواه برای «توافق»، اختلاف عددی دو مجموعه مستقل A و B "
        "را مستقیماً گزارش می‌کند. هر اختلاف معنادار در جهت یا سهم بهبود باید در تفسیر سیاست ذکر شود."
    )

    add_heading_fa(doc, "۵. نمودارهای اصلی", 1)
    main_figs = [
        p for p in figures
        if p.name.startswith("Figure_")
    ]
    for p in main_figs:
        doc.add_picture(str(p), width=Inches(6.6))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.add_run(p.stem.replace("_", " "))

    add_heading_fa(doc, "۶. محدودیت‌ها", 1)
    limitations = [
        "۴۰۹۶ ردیف طراحی سوبول، ۴۰۹۶ مشاهده مستقل از دنیای واقعی نیستند.",
        "صدک‌های اثر سیاست، فاصله اطمینان آماری نام‌گذاری نشده‌اند.",
        "تفاوت نسبی از تفاوت مطلق جدا گزارش شده است؛ برای قابلیت انسانی نیز تفاوت مطلق با درصد تغییر نسبی یکی نیست.",
        "این تحلیل فقط چهار پیامد مدل را پوشش می‌دهد. هزینه اجرای سیاست و فرصت‌های از دست‌رفته ناشی از عدم پذیرش گزینه‌ها به‌طور کامل در این چهار معیار بازنمایی نشده‌اند.",
        "هیچ وزن‌دهی، امتیاز ترکیبی یا سیاست برنده مطلق تعریف نشده است.",
        "پارامترهای نامطمئن در فایل Export به‌صورت ستون ثابت در سطح Run ثبت شده‌اند؛ از این قالب نمی‌توان یک سری زمانی مستقل از خود پارامترها برای آزمون تغییرات درون‌Run استخراج کرد.",
    ]
    for item in limitations:
        add_rtl_paragraph(doc, "• " + item)

    add_heading_fa(doc, "۷. فایل‌ها و بازتولید", 1)
    add_rtl_paragraph(
        doc,
        "کد تحویلی Policy_Analysis.py کپی همان نسخه‌ای است که این خروجی‌ها را تولید کرده است. "
        "اثر انگشت SHA-256 فایل‌های ورودی و نسخه کتابخانه‌های پایتون در Policy_Data_Checks.json ثبت شده‌اند."
    )
    for f in output_files:
        add_rtl_paragraph(doc, "• " + f)

    doc.save(out_path)


def write_failure_report(out_path: Path, qc_report: Dict):
    doc = Document()
    add_heading_fa(doc, "گزارش تشخیصی تحلیل سیاست‌ها", 1)
    add_rtl_paragraph(
        doc,
        "حداقل یک کنترل کیفیت ضروری رد شده است. مطابق پروتکل پژوهش، تحلیل مقایسه‌ای نهایی متوقف شد "
        "و هیچ ردیفی حذف، جابه‌جا، جایگزین یا میان‌یابی نشد."
    )
    add_rtl_paragraph(
        doc,
        "جزئیات خطا در فایل Policy_Data_Checks.json ثبت شده است."
    )
    if qc_report.get("fatal_error"):
        add_rtl_paragraph(doc, "خطای اصلی: " + str(qc_report["fatal_error"]))
    doc.save(out_path)


# ============================================================
# README
# ============================================================

def write_readme(path: Path, output_dir: Path):
    text = f"""راهنمای بازتولید تحلیل پایداری سیاست‌ها — بازسازی Phase 2
=============================================================

نسخه کد: {CODE_VERSION}

هدف
----
این برنامه کنترل کیفیت و مقایسه آماری زوجی Base با سه سیاست را روی خروجی‌های
بازسازی‌شده Phase 2 انجام می‌دهد. مدل ونسیم را تغییر نمی‌دهد، کالیبره نمی‌کند،
دوباره شبیه‌سازی نمی‌کند و یادگیری ماشین انجام نمی‌دهد.

فایل‌های ورودی مورد انتظار
--------------------------
BaseRun_Part_One.tab
BaseRun_Part_Two.tab
Global_Sensitivity_Samples.tab
Global_Sensitivity_Samples_Extension.tab
Phase2_Rebuild_Run_QC.json

Policy_Adaptive_Admission_Control_Part_One.tab
Policy_Adaptive_Admission_Control_Part_Two.tab
Policy_Protected_Evaluation_Part_One.tab
Policy_Protected_Evaluation_Part_Two.tab
Policy_Additional_Training_Time_Part_One.tab
Policy_Additional_Training_Time_Part_Two.tab

نکته مهم
---------
Simulation mapping به‌صورت داخلی از ساختار عددی تأییدشده 512 بلوک × 8 ردیف
ساخته می‌شود. بنابراین فایل خارجی Simulation_Row_Map یا Sensitivity_Design
برای این نسخه لازم نیست.

پیش‌نیازها
-----------
Python 3
numpy
pandas
matplotlib
python-docx

اجرای برنامه
------------
1) CMD/Terminal را در پوشه Phase02_Policy_Robustness_Rebuild باز کن.
2) محیط مجازی را فعال کن.
3) اجرا:

python Policy_Analysis_Rebuild.py

خروجی‌ها
--------
پوشه Policy_Analysis_Results در همان پوشه پروژه ساخته می‌شود.

فایل‌های اصلی:
Policy_Data_Checks.json
Policy_Outcome_Metrics.csv
Policy_Paired_Comparisons.csv
Policy_Robustness_Summary.csv
Policy_Tradeoffs_Summary.csv
Policy_Analysis_Report_FA.docx
Policy_Analysis.py
README_FA.txt
Phase2_Output_Manifest.csv
Figures\\*.png

نکات روش‌شناختی
---------------
- اجرای پیش‌QC باید PASSED باشد.
- Base Part One مستقیماً با Global_Sensitivity_Samples.tab کنترل می‌شود.
- Base Part Two مستقیماً با Global_Sensitivity_Samples_Extension.tab کنترل می‌شود.
- Part Two در تحلیل به شناسه سراسری 2049..4096 نگاشت می‌شود.
- ساختار 512 بلوک × 8 ردیف از خود 4096 ردیف Sample به‌صورت عددی کنترل می‌شود.
- هر Policy فقط پس از تطبیق مستقیم شش پارامتر با Base متناظر مقایسه می‌شود.
- خلاصه‌های اصلی برای 512 بردار A و 512 بردار B جداگانه گزارش می‌شوند.
- 4096 ردیف فقط خلاصه تکمیلی طراحی هستند.
- برای Unresolved Candidate Pool مقدار کمتر بهتر است؛ برای سه معیار اصلی دیگر مقدار بیشتر بهتر است.
- «تفاوت ناچیز» فقط تلورانس عددی فایل است و آستانه اهمیت مدیریتی نیست.
- هیچ امتیاز ترکیبی یا سیاست برنده مطلق تعریف نمی‌شود.

تلورانس‌ها
----------
Parameter matching: atol={PARAM_ATOL}, rtol={PARAM_RTOL}
Initial-state equality: atol={STATE_EQUAL_ATOL}, rtol={STATE_EQUAL_RTOL}
Stock bounds tolerance: atol={BOUND_ATOL}
Negligible paired difference: atol={EFFECT_ATOL}, rtol={EFFECT_RTOL}
Relative-improvement denominator near-zero tolerance: {RELATIVE_DENOM_ATOL}

پوشه خروجی این اجرا
-------------------
{output_dir}
"""
    path.write_text(text, encoding="utf-8")


# ============================================================
# Main
# ============================================================

def main():
    inputs = select_inputs()

    output_dir = inputs["output_parent"] / "Policy_Analysis_Results"
    ensure_dir(output_dir)
    figures_dir = output_dir / "Figures"
    ensure_dir(figures_dir)

    # Copy exact executed code early.
    source_code = Path(__file__).resolve()
    delivered_code = output_dir / "Policy_Analysis.py"
    if source_code != delivered_code:
        shutil.copy2(source_code, delivered_code)

    readme_path = output_dir / "README_FA.txt"
    write_readme(readme_path, output_dir)

    qc_path = output_dir / "Policy_Data_Checks.json"
    report_path = output_dir / "Policy_Analysis_Report_FA.docx"

    qc_report = {
        "analysis": "Paired policy robustness analysis under Sobol parameter uncertainty",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "fatal_error": None,
        "tolerances": {
            "parameter_matching_atol": PARAM_ATOL,
            "parameter_matching_rtol": PARAM_RTOL,
            "initial_state_equality_atol": STATE_EQUAL_ATOL,
            "initial_state_equality_rtol": STATE_EQUAL_RTOL,
            "stock_bounds_atol": BOUND_ATOL,
            "negligible_effect_atol": EFFECT_ATOL,
            "negligible_effect_rtol": EFFECT_RTOL,
            "relative_denominator_near_zero_atol": RELATIVE_DENOM_ATOL,
            "interpretation": (
                "These are numerical/file-precision tolerances and are not thresholds "
                "for managerial importance."
            ),
        },
        "study_grid": {
            "start_month": START_MONTH,
            "end_month": END_MONTH,
            "save_interval_month": SAVE_INTERVAL_MONTH,
            "time_points": EXPECTED_TIME_POINTS,
        },
        "inputs": {},
        "design_checks": {},
        "base_part_classification": {},
        "status_checks": {},
        "cross_status_checks": {},
        "versions": {
            "python": sys.version,
            "numpy": safe_pkg_version("numpy"),
            "pandas": safe_pkg_version("pandas"),
            "matplotlib": safe_pkg_version("matplotlib"),
            "python-docx": safe_pkg_version("python-docx"),
        },
    }

    try:
        # Required policy files
        policy_paths = {}
        missing_policy = []
        for policy in POLICIES:
            policy_paths[policy] = {}
            for part in [1, 2]:
                p = inputs["policy_dir"] / POLICY_FILES[policy][part]
                if not p.exists():
                    missing_policy.append(str(p))
                policy_paths[policy][part] = p

        if missing_policy:
            raise EssentialQCError(
                "Missing policy export file(s):\n" + "\n".join(missing_policy)
            )

        # Fingerprints
        all_input_paths = {
            "BaseRun_Part_One.tab": inputs["base_parts"][1],
            "BaseRun_Part_Two.tab": inputs["base_parts"][2],
            "Global_Sensitivity_Samples.tab": inputs["sample_part1"],
            "Global_Sensitivity_Samples_Extension.tab": inputs["sample_part2"],
            "Phase2_Rebuild_Run_QC.json": inputs["pre_qc"],
        }
        for policy in POLICIES:
            for part in [1, 2]:
                all_input_paths[f"{policy} Part {part}"] = policy_paths[policy][part]

        all_input_paths["Executed Policy_Analysis.py"] = source_code

        print("1/10 Computing SHA-256 fingerprints...")
        for label, p in all_input_paths.items():
            qc_report["inputs"][label] = {
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        json_dump(qc_report, qc_path)

        print("2/10 Loading and validating rebuilt Phase-2 sample/design files...")

        pre_qc = json.loads(inputs["pre_qc"].read_text(encoding="utf-8-sig"))
        if pre_qc.get("overall_status") != "PASSED":
            raise EssentialQCError(
                "Phase2_Rebuild_Run_QC.json is not PASSED. "
                "Run Phase2_Rebuild_Run_QC.py successfully before this analysis."
            )
        qc_report["design_checks"]["rebuild_pre_qc"] = {
            "passed": True,
            "source": str(inputs["pre_qc"]),
            "overall_status": pre_qc.get("overall_status"),
            "code_version": pre_qc.get("code_version"),
        }

        sample1 = load_samples(inputs["sample_part1"])
        sample2 = load_samples(inputs["sample_part2"])
        full_samples = pd.concat([sample1, sample2], ignore_index=True)

        if list(sample1.columns) != PARAMETERS or list(sample2.columns) != PARAMETERS:
            raise EssentialQCError(
                "Sample parameter column order does not match the fixed study order."
            )

        qc_report["design_checks"]["sample_parameter_order"] = {
            "passed": True,
            "part_one": list(sample1.columns),
            "part_two": list(sample2.columns),
            "expected": PARAMETERS,
        }

        qc_report["design_checks"]["hybrid_block_structure"] = verify_hybrid_blocks(
            full_samples
        )

        full_mapping = build_full_mapping()
        qc_report["design_checks"]["internal_row_mapping"] = {
            "passed": True,
            "source": "Derived deterministically from the verified 4096-row sample order",
            "rows": int(len(full_mapping)),
            "blocks": int(full_mapping["Sampling Block"].nunique()),
            "part_one_rows": int((full_mapping["Part"] == 1).sum()),
            "part_two_rows": int((full_mapping["Part"] == 2).sum()),
            "global_simulation_sequence_exact_1_to_4096": bool(
                np.array_equal(
                    full_mapping["Global Simulation"].to_numpy(dtype=int),
                    np.arange(1, 4097)
                )
            ),
        }

        print("3/10 Validating Base Part One and Part Two against the confirmed sample files...")
        base_parts = inputs["base_parts"]

        base_param_1 = read_export_params(base_parts[1])
        base_param_2 = read_export_params(base_parts[2])

        ok1, d1 = compare_param_table_to_sample(base_param_1, sample1)
        ok2, d2 = compare_param_table_to_sample(base_param_2, sample2)

        qc_report["base_part_classification"] = {
            "mode": "Fixed filenames from rebuilt Phase-2 project folder",
            "assigned_part_one": str(base_parts[1]),
            "assigned_part_two": str(base_parts[2]),
            "part_one_matches_Global_Sensitivity_Samples.tab": bool(ok1),
            "part_two_matches_Global_Sensitivity_Samples_Extension.tab": bool(ok2),
            "part_one_diagnostics": d1,
            "part_two_diagnostics": d2,
        }

        if not ok1:
            raise EssentialQCError(
                "BaseRun_Part_One.tab does not match Global_Sensitivity_Samples.tab."
            )
        if not ok2:
            raise EssentialQCError(
                "BaseRun_Part_Two.tab does not match Global_Sensitivity_Samples_Extension.tab."
            )

        json_dump(qc_report, qc_path)

        print("4/10 Processing Base (4096 runs)...")
        status_data = {}
        status_data["Base"] = process_status(
            "Base",
            base_parts,
            sample1,
            sample2,
            full_mapping,
        )
        qc_report["status_checks"]["Base"] = status_data["Base"].qc
        json_dump(qc_report, qc_path)

        print("5/10 Processing Adaptive Admission Control policy...")
        status_data["Policy_Adaptive_Admission_Control"] = process_status(
            "Policy_Adaptive_Admission_Control",
            policy_paths["Policy_Adaptive_Admission_Control"],
            sample1,
            sample2,
            full_mapping,
        )
        qc_report["status_checks"]["Policy_Adaptive_Admission_Control"] = (
            status_data["Policy_Adaptive_Admission_Control"].qc
        )
        json_dump(qc_report, qc_path)

        print("6/10 Processing Protected Evaluation policy...")
        status_data["Policy_Protected_Evaluation"] = process_status(
            "Policy_Protected_Evaluation",
            policy_paths["Policy_Protected_Evaluation"],
            sample1,
            sample2,
            full_mapping,
        )
        qc_report["status_checks"]["Policy_Protected_Evaluation"] = (
            status_data["Policy_Protected_Evaluation"].qc
        )
        json_dump(qc_report, qc_path)

        print("7/10 Processing Additional Training Time policy...")
        status_data["Policy_Additional_Training_Time"] = process_status(
            "Policy_Additional_Training_Time",
            policy_paths["Policy_Additional_Training_Time"],
            sample1,
            sample2,
            full_mapping,
        )
        qc_report["status_checks"]["Policy_Additional_Training_Time"] = (
            status_data["Policy_Additional_Training_Time"].qc
        )

        print("8/10 Running cross-status paired QC...")
        qc_report["cross_status_checks"]["initial_values"] = validate_initial_values(
            status_data
        )
        qc_report["cross_status_checks"]["policy_parameters_vs_base"] = (
            validate_policy_vs_base_parameters(status_data)
        )

        # Time-grid equality is structurally enforced because every file passed exact
        # T1..T1921 checks for the same four stock names.
        qc_report["cross_status_checks"]["time_grid_alignment"] = {
            "passed": True,
            "basis": (
                "Every Base and policy part contains the exact ordered T1..T1921 columns "
                "for all four state variables; T1=0 month and T1921=60 months with "
                "SAVE_INTERVAL=0.03125 month."
            ),
        }

        qc_report["overall_status"] = "PASSED"
        json_dump(qc_report, qc_path)

        print("9/10 Building paired comparisons, summaries, and figures...")

        outcome_metrics = pd.concat(
            [status_data[s].metrics for s in ["Base"] + POLICIES],
            ignore_index=True,
        )

        paired = build_paired_comparisons(status_data)
        robustness = summarize_robustness(paired)
        tradeoffs = summarize_tradeoffs(paired)

        metrics_path = output_dir / "Policy_Outcome_Metrics.csv"
        paired_path = output_dir / "Policy_Paired_Comparisons.csv"
        robustness_path = output_dir / "Policy_Robustness_Summary.csv"
        tradeoffs_path = output_dir / "Policy_Tradeoffs_Summary.csv"

        outcome_metrics.to_csv(metrics_path, index=False)
        paired.to_csv(paired_path, index=False)
        robustness.to_csv(robustness_path, index=False)
        tradeoffs.to_csv(tradeoffs_path, index=False)

        figures = create_figures(
            status_data,
            paired,
            robustness,
            figures_dir,
        )

        print("10/10 Writing Persian Word report and final audit...")
        output_files = [
            qc_path.name,
            metrics_path.name,
            paired_path.name,
            robustness_path.name,
            tradeoffs_path.name,
            report_path.name,
            delivered_code.name,
            readme_path.name,
        ] + [f"Figures/{p.name}" for p in figures]

        write_report(
            report_path,
            qc_report,
            robustness,
            tradeoffs,
            figures,
            output_files,
        )

        # Final output fingerprints.
        # IMPORTANT: Policy_Data_Checks.json intentionally does NOT hash itself.
        # A cryptographic hash embedded inside the same mutable JSON becomes stale
        # as soon as the JSON is rewritten. Instead, a separate manifest is created
        # AFTER the final QC JSON has been written.
        qc_report["outputs"] = {}
        for rel in output_files:
            if rel == qc_path.name:
                continue
            p = output_dir / rel
            if p.exists():
                qc_report["outputs"][rel] = {
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }

        qc_report["provenance_note"] = {
            "policy_data_checks_self_hash": "INTENTIONALLY_OMITTED",
            "reason": (
                "A file cannot contain a stable cryptographic hash of its own final bytes. "
                "The final SHA-256 of Policy_Data_Checks.json is therefore recorded in "
                "Phase2_Output_Manifest.csv, which is written after the QC JSON is finalized."
            ),
        }

        qc_report["overall_status"] = "PASSED"
        json_dump(qc_report, qc_path)

        # Write a separate immutable-style output manifest AFTER finalizing the QC JSON.
        # The manifest hashes every final deliverable, including Policy_Data_Checks.json,
        # but intentionally does not hash itself.
        manifest_path = output_dir / "Phase2_Output_Manifest.csv"
        manifest_rows = []

        final_manifest_files = list(output_files)
        for rel in final_manifest_files:
            p = output_dir / rel
            if p.exists():
                manifest_rows.append({
                    "file": rel,
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                })

        pd.DataFrame(
            manifest_rows,
            columns=["file", "size_bytes", "sha256"],
        ).to_csv(manifest_path, index=False)

        print()
        print("====================================================")
        print("POLICY ROBUSTNESS ANALYSIS COMPLETE")
        print("====================================================")
        print("Overall QC status: PASSED")
        print("Output folder:")
        print(output_dir)
        print()
        print("Main deliverables:")
        for f in [
            "Policy_Data_Checks.json",
            "Policy_Outcome_Metrics.csv",
            "Policy_Paired_Comparisons.csv",
            "Policy_Robustness_Summary.csv",
            "Policy_Tradeoffs_Summary.csv",
            "Policy_Analysis_Report_FA.docx",
            "Policy_Analysis.py",
            "README_FA.txt",
            "Phase2_Output_Manifest.csv",
        ]:
            print(" -", f)

        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo(
                "Analysis complete",
                "کنترل کیفیت PASSED شد و تحلیل کامل شد.\n\n"
                f"خروجی‌ها در این پوشه ذخیره شدند:\n{output_dir}"
            )
            root.destroy()
        except Exception:
            pass

    except Exception as exc:
        qc_report["overall_status"] = "FAILED"
        qc_report["fatal_error"] = str(exc)
        qc_report["traceback"] = traceback.format_exc()
        json_dump(qc_report, qc_path)

        try:
            write_failure_report(report_path, qc_report)
        except Exception:
            pass

        print()
        print("====================================================")
        print("ANALYSIS STOPPED: ESSENTIAL QC FAILED")
        print("====================================================")
        print(str(exc))
        print()
        print("Diagnostic file:")
        print(qc_path)
        print()
        print("No final paired-comparison analysis was completed.")

        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                "QC failed",
                "حداقل یک کنترل ضروری رد شد و تحلیل نهایی متوقف شد.\n\n"
                f"جزئیات:\n{exc}\n\n"
                f"فایل تشخیصی:\n{qc_path}"
            )
            root.destroy()
        except Exception:
            pass

        raise


if __name__ == "__main__":
    main()
