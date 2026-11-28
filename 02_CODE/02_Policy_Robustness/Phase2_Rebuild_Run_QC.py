# -*- coding: utf-8 -*-
"""
Phase2_Rebuild_Run_QC.py
Version 2R-QC.1.0

QC only. This script DOES NOT modify any Vensim output.
It audits the eight rebuilt .tab exports against the two fixed sample files.
"""

from pathlib import Path
import hashlib
import json
import math
import re
import traceback

import numpy as np
import pandas as pd

CODE_VERSION = "2R-QC.1.0"

ROOT = Path(__file__).resolve().parent
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parent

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

FILES = {
    "Base": {
        1: "BaseRun_Part_One.tab",
        2: "BaseRun_Part_Two.tab",
    },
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

SAMPLES = {
    1: "Global_Sensitivity_Samples.tab",
    2: "Global_Sensitivity_Samples_Extension.tab",
}

EXPECTED_ROWS = 2048
EXPECTED_TIME_POINTS = 1921
EXPECTED_COLUMNS = 1 + len(PARAMETERS) + len(STOCKS) * EXPECTED_TIME_POINTS

PARAM_ATOL = 1e-6
PARAM_RTOL = 1e-9
STATE_ATOL = 1e-6
STATE_RTOL = 1e-9
BOUND_ATOL = 1e-8
CHUNK_SIZE = 16

EXPECTED_RANGES = {
    "Substitution Erosion Rate": (0.4, 1.0),
    "Capability Recovery Time": (0.25, 0.75),
    "Knowledge Lifetime": (0.25, 0.75),
    "Shortcut Evaluation Effort": (0.2, 0.5),
    "Innovation Maintenance Load": (0.25, 0.75),
    "Knowledge Capacity Gain": (0.25, 0.75),
}


class QCError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sample(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise QCError(f"Missing sample file: {path}")

    df = pd.read_csv(path, sep="\t")

    if list(df.columns) != PARAMETERS:
        raise QCError(
            f"{path.name}: expected exactly these 6 columns in this order:\n"
            + "\n".join(PARAMETERS)
            + f"\nObserved:\n{list(df.columns)}"
        )

    if len(df) != EXPECTED_ROWS:
        raise QCError(
            f"{path.name}: expected {EXPECTED_ROWS} rows, found {len(df)}"
        )

    x = df.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise QCError(f"{path.name}: non-finite values found.")

    for p, (lo, hi) in EXPECTED_RANGES.items():
        vals = df[p].to_numpy(float)
        if vals.min() < lo - 1e-12 or vals.max() > hi + 1e-12:
            raise QCError(
                f"{path.name}: {p} outside expected range [{lo}, {hi}]"
            )

    return df


def verify_4096_design(s1: pd.DataFrame, s2: pd.DataFrame):
    full = pd.concat([s1, s2], ignore_index=True)
    arr = full[PARAMETERS].to_numpy(float)

    if arr.shape != (4096, 6):
        raise QCError(f"Combined design should be 4096x6, found {arr.shape}")

    failures = []
    max_diff = 0.0

    for block in range(512):
        s = block * 8
        A = arr[s]
        B = arr[s + 7]

        for j, p in enumerate(PARAMETERS):
            expected = A.copy()
            expected[j] = B[j]
            observed = arr[s + 1 + j]
            d = float(np.max(np.abs(observed - expected)))
            max_diff = max(max_diff, d)

            if not np.allclose(observed, expected, atol=1e-12, rtol=1e-12):
                failures.append(
                    {
                        "sampling_block": block + 1,
                        "replaced_parameter": p,
                        "max_abs_difference": d,
                    }
                )

    if failures:
        raise QCError(
            f"4096-row A + 6 hybrid + B design failed: {len(failures)} failures."
        )

    return {
        "combined_rows": 4096,
        "sampling_blocks": 512,
        "rows_per_block": 8,
        "hybrid_failures": 0,
        "max_hybrid_abs_difference": max_diff,
    }


def inspect_header(path: Path):
    cols = list(pd.read_csv(path, sep="\t", nrows=0).columns)

    if len(cols) != EXPECTED_COLUMNS:
        raise QCError(
            f"{path.name}: expected {EXPECTED_COLUMNS} columns, found {len(cols)}."
        )

    if "Simulation" not in cols:
        raise QCError(f"{path.name}: missing Simulation column.")

    missing_params = [p for p in PARAMETERS if p not in cols]
    if missing_params:
        raise QCError(f"{path.name}: missing parameter columns: {missing_params}")

    by_stock = {}
    for stock in STOCKS:
        matches = []
        for c in cols:
            m = re.fullmatch(r"T(\d+)\s+" + re.escape(stock), str(c))
            if m:
                matches.append((int(m.group(1)), c))

        matches.sort(key=lambda z: z[0])
        ids = [i for i, _ in matches]

        if ids != list(range(1, EXPECTED_TIME_POINTS + 1)):
            raise QCError(
                f"{path.name}: {stock} does not contain exact T1..T{EXPECTED_TIME_POINTS}."
            )

        by_stock[stock] = [c for _, c in matches]

    expected_set = {"Simulation", *PARAMETERS}
    for stock in STOCKS:
        expected_set.update(by_stock[stock])

    extra = [c for c in cols if c not in expected_set]
    if extra:
        raise QCError(
            f"{path.name}: unexpected export columns detected, first examples: {extra[:10]}"
        )

    return {
        "columns": cols,
        "time_columns_by_stock": by_stock,
    }


def audit_export(path: Path, expected_sample: pd.DataFrame):
    header = inspect_header(path)
    time_cols = header["time_columns_by_stock"]

    usecols = ["Simulation"] + PARAMETERS
    for stock in STOCKS:
        usecols.extend(time_cols[stock])

    row_count = 0
    sims = []
    param_max_diff = {p: 0.0 for p in PARAMETERS}
    param_bad_count = {p: 0 for p in PARAMETERS}

    stock_checks = {
        s: {
            "nan_count": 0,
            "inf_count": 0,
            "minimum": math.inf,
            "maximum": -math.inf,
            "below_zero_beyond_tolerance_count": 0,
            "initial_minimum": math.inf,
            "initial_maximum": -math.inf,
            "final_minimum": math.inf,
            "final_maximum": -math.inf,
        }
        for s in STOCKS
    }
    stock_checks["Human Cognitive Evaluation Capability"][
        "above_100_beyond_tolerance_count"
    ] = 0

    expected_sample_arr = expected_sample[PARAMETERS].to_numpy(float)

    for chunk in pd.read_csv(
        path,
        sep="\t",
        usecols=usecols,
        chunksize=CHUNK_SIZE,
    ):
        n = len(chunk)
        start = row_count
        stop = row_count + n

        if stop > EXPECTED_ROWS:
            raise QCError(f"{path.name}: more than {EXPECTED_ROWS} rows.")

        sim = pd.to_numeric(chunk["Simulation"], errors="coerce").to_numpy(float)
        if not np.isfinite(sim).all():
            raise QCError(f"{path.name}: nonnumeric Simulation IDs.")
        sims.extend(sim.astype(int).tolist())

        expected_chunk = expected_sample_arr[start:stop]

        for j, p in enumerate(PARAMETERS):
            observed = pd.to_numeric(chunk[p], errors="coerce").to_numpy(float)

            if not np.isfinite(observed).all():
                raise QCError(f"{path.name}: non-finite parameter values in {p}.")

            expected = expected_chunk[:, j]
            diff = np.abs(observed - expected)
            param_max_diff[p] = max(
                param_max_diff[p],
                float(np.max(diff)) if len(diff) else 0.0,
            )

            bad = ~np.isclose(
                observed,
                expected,
                atol=PARAM_ATOL,
                rtol=PARAM_RTOL,
            )
            param_bad_count[p] += int(np.sum(bad))

        for stock in STOCKS:
            arr = chunk[time_cols[stock]].apply(
                pd.to_numeric, errors="coerce"
            ).to_numpy(float)

            sc = stock_checks[stock]

            sc["nan_count"] += int(np.isnan(arr).sum())
            sc["inf_count"] += int(np.isinf(arr).sum())

            finite = arr[np.isfinite(arr)]
            if finite.size:
                sc["minimum"] = min(sc["minimum"], float(np.min(finite)))
                sc["maximum"] = max(sc["maximum"], float(np.max(finite)))

            sc["below_zero_beyond_tolerance_count"] += int(
                np.sum(arr < -BOUND_ATOL)
            )

            init = arr[:, 0]
            final = arr[:, -1]

            finite_init = init[np.isfinite(init)]
            finite_final = final[np.isfinite(final)]

            if finite_init.size:
                sc["initial_minimum"] = min(
                    sc["initial_minimum"], float(np.min(finite_init))
                )
                sc["initial_maximum"] = max(
                    sc["initial_maximum"], float(np.max(finite_init))
                )

            if finite_final.size:
                sc["final_minimum"] = min(
                    sc["final_minimum"], float(np.min(finite_final))
                )
                sc["final_maximum"] = max(
                    sc["final_maximum"], float(np.max(finite_final))
                )

            if stock == "Human Cognitive Evaluation Capability":
                sc["above_100_beyond_tolerance_count"] += int(
                    np.sum(arr > 100.0 + BOUND_ATOL)
                )

        row_count += n

    if row_count != EXPECTED_ROWS:
        raise QCError(
            f"{path.name}: expected {EXPECTED_ROWS} rows, found {row_count}."
        )

    expected_sim = list(range(1, EXPECTED_ROWS + 1))
    if sims != expected_sim:
        raise QCError(
            f"{path.name}: Simulation sequence is not exact 1..{EXPECTED_ROWS}."
        )

    for p in PARAMETERS:
        if param_bad_count[p] > 0:
            raise QCError(
                f"{path.name}: parameter mismatch vs sample for {p}; "
                f"{param_bad_count[p]} rows exceed tolerance."
            )

    for stock, sc in stock_checks.items():
        if sc["nan_count"] > 0 or sc["inf_count"] > 0:
            raise QCError(
                f"{path.name}: NaN/Inf detected in {stock}."
            )
        if sc["below_zero_beyond_tolerance_count"] > 0:
            raise QCError(
                f"{path.name}: negative values beyond tolerance in {stock}."
            )

    hc = stock_checks["Human Cognitive Evaluation Capability"]
    if hc["above_100_beyond_tolerance_count"] > 0:
        raise QCError(
            f"{path.name}: Human Cognitive Evaluation Capability > 100."
        )

    return {
        "file": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
        "rows": row_count,
        "columns": len(header["columns"]),
        "simulation_sequence_exact_1_to_2048": True,
        "parameter_max_abs_difference_vs_sample": param_max_diff,
        "parameter_count_above_tolerance": param_bad_count,
        "stock_checks": stock_checks,
    }


def compare_initials(all_results):
    base_refs = {}

    for part in [1, 2]:
        b = all_results["Base"][part]["stock_checks"]
        base_refs[part] = {}
        for stock in STOCKS:
            base_refs[part][stock] = (
                b[stock]["initial_minimum"],
                b[stock]["initial_maximum"],
            )

    checks = {}

    for status, parts in all_results.items():
        checks[status] = {}
        for part in [1, 2]:
            checks[status][part] = {}
            for stock in STOCKS:
                cur = parts[part]["stock_checks"][stock]
                bmin, bmax = base_refs[part][stock]

                ok = (
                    np.isclose(
                        cur["initial_minimum"], bmin,
                        atol=STATE_ATOL, rtol=STATE_RTOL
                    )
                    and np.isclose(
                        cur["initial_maximum"], bmax,
                        atol=STATE_ATOL, rtol=STATE_RTOL
                    )
                )

                checks[status][part][stock] = {
                    "initial_minimum": cur["initial_minimum"],
                    "initial_maximum": cur["initial_maximum"],
                    "base_initial_minimum": bmin,
                    "base_initial_maximum": bmax,
                    "match_base": bool(ok),
                }

                if not ok:
                    raise QCError(
                        f"Initial-state mismatch: {status}, Part {part}, {stock}"
                    )

    return checks


def summarize(all_results):
    rows = []
    for status, parts in all_results.items():
        for part, result in parts.items():
            row = {
                "Status": status,
                "Part": part,
                "Rows": result["rows"],
                "Columns": result["columns"],
                "Simulation IDs OK": result[
                    "simulation_sequence_exact_1_to_2048"
                ],
                "Max Parameter Abs Diff": max(
                    result["parameter_max_abs_difference_vs_sample"].values()
                ),
                "Parameter Mismatch Count": sum(
                    result["parameter_count_above_tolerance"].values()
                ),
                "NaN Count": sum(
                    s["nan_count"] for s in result["stock_checks"].values()
                ),
                "Inf Count": sum(
                    s["inf_count"] for s in result["stock_checks"].values()
                ),
                "Negative Count": sum(
                    s["below_zero_beyond_tolerance_count"]
                    for s in result["stock_checks"].values()
                ),
                "HCEC Above 100 Count": result["stock_checks"][
                    "Human Cognitive Evaluation Capability"
                ]["above_100_beyond_tolerance_count"],
                "SHA256": result["sha256"],
            }
            rows.append(row)

    return pd.DataFrame(rows)


def main():
    qc_out = ROOT / "Phase2_Rebuild_Run_QC.json"
    summary_out = ROOT / "Phase2_Rebuild_Run_QC_Summary.csv"

    report = {
        "phase": "Phase 2 Rebuild — Vensim export QC",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "root": str(ROOT),
        "fatal_error": None,
        "sample_design_check": {},
        "export_checks": {},
        "cross_status_initial_state_check": {},
        "warnings": [],
    }

    try:
        print("PHASE 2 REBUILD — VENSIM EXPORT QC")
        print("=" * 60)
        print("Project folder:")
        print(ROOT)
        print()

        required = [
            ROOT / SAMPLES[1],
            ROOT / SAMPLES[2],
        ]
        for status in FILES:
            for part in [1, 2]:
                required.append(ROOT / FILES[status][part])

        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise QCError(
                "Missing required files:\n" + "\n".join(missing)
            )

        print("1/4 Checking the two sample files and the 4096-row design...")
        samples = {
            1: load_sample(ROOT / SAMPLES[1]),
            2: load_sample(ROOT / SAMPLES[2]),
        }
        report["sample_design_check"] = verify_4096_design(
            samples[1], samples[2]
        )

        print("2/4 Auditing all eight Vensim .tab exports...")
        all_results = {}

        total = 8
        k = 0
        for status, parts in FILES.items():
            all_results[status] = {}
            report["export_checks"][status] = {}

            for part in [1, 2]:
                k += 1
                path = ROOT / parts[part]
                print(f"   [{k}/{total}] {path.name}")
                result = audit_export(path, samples[part])
                all_results[status][part] = result
                report["export_checks"][status][f"part_{part}"] = result

        print("3/4 Checking initial-state consistency across all statuses...")
        report["cross_status_initial_state_check"] = compare_initials(
            all_results
        )

        for policy in [
            "Policy_Adaptive_Admission_Control",
            "Policy_Protected_Evaluation",
            "Policy_Additional_Training_Time",
        ]:
            for part in [1, 2]:
                h_base = all_results["Base"][part]["sha256"]
                h_pol = all_results[policy][part]["sha256"]
                if h_base == h_pol:
                    report["warnings"].append(
                        f"{policy} Part {part} is byte-identical to Base."
                    )

        print("4/4 Writing QC outputs...")
        summary = summarize(all_results)
        summary.to_csv(summary_out, index=False)

        report["overall_status"] = "PASSED"
        report["summary_file"] = str(summary_out)
        qc_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print()
        print("=" * 60)
        print("PHASE 2 REBUILD QC PASSED")
        print("=" * 60)
        print("Sample design: PASSED")
        print("Eight exports checked: 8/8")
        print("Rows per export: 2048")
        print("Expected columns per export: 7691")
        print("Parameter-to-sample matching: PASSED")
        print("Simulation order 1..2048: PASSED")
        print("NaN/Inf/bounds checks: PASSED")
        print("Cross-status initial states: PASSED")
        print()
        if report["warnings"]:
            print("WARNINGS:")
            for w in report["warnings"]:
                print(" -", w)
        else:
            print("Warnings: none")
        print()
        print("Created:")
        print(qc_out)
        print(summary_out)

    except Exception as exc:
        report["overall_status"] = "FAILED"
        report["fatal_error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        qc_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print()
        print("=" * 60)
        print("PHASE 2 REBUILD QC FAILED")
        print("=" * 60)
        print(str(exc))
        print()
        print("Failure report:")
        print(qc_out)
        raise


if __name__ == "__main__":
    main()
