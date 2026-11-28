#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 3A — Frozen Phase-2 data audit and A/B learning dataset construction
Code version: 3A.2.0-REBUILD

Purpose
-------
1) Accept ONLY the frozen Phase-2 paired-comparison file.
2) Verify its exact SHA-256 fingerprint.
3) Re-audit the 4096-run Saltelli-like block structure for each policy.
4) Keep only the independent A and B rows (512 + 512 per policy).
5) Recompute all four paired-improvement targets from Base and Policy values.
6) Verify exact agreement with the frozen Phase-2 target columns.
7) Write a compact ML-ready dataset for 12 policy × outcome prediction problems.
8) Produce QC metadata and target-screening summaries.

No train/test split is created here.
No machine-learning model is fitted here.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_VERSION = "3A.2.0-REBUILD"

FROZEN_PHASE2_SHA256 = (
    "398ec38e4f26b4ac91e684ccb5383fcc669e2201cb802efea13ff43af3a3f6ee"
)

INPUT_FILENAME = "Policy_Paired_Comparisons.csv"

POLICIES = [
    "Policy_Adaptive_Admission_Control",
    "Policy_Protected_Evaluation",
    "Policy_Additional_Training_Time",
]

PARAMETERS = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

METRICS = [
    "Unresolved Candidate Pool - Time Average",
    "Human Cognitive Evaluation Capability - Month 60",
    "Validated Organizational Knowledge Base - Month 60",
    "Active Innovation Portfolio - Month 60",
]

A_ROLE = "First independent vector (A)"
B_ROLE = "Second independent vector (B)"

EXPECTED_TOTAL_ROWS = 3 * 4096
EXPECTED_ROWS_PER_POLICY = 4096
EXPECTED_BLOCKS = 512
EXPECTED_ROWS_PER_BLOCK = 8
EXPECTED_AB_ROWS_PER_POLICY = 1024
EXPECTED_A_ROWS_PER_POLICY = 512
EXPECTED_B_ROWS_PER_POLICY = 512
EXPECTED_AB_TOTAL = 3072

NUMERIC_ATOL = 1e-10
NUMERIC_RTOL = 1e-12


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dump_json(obj, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def percentile(x: pd.Series, q: float) -> float:
    return float(np.quantile(x.to_numpy(dtype=float), q))


def main() -> None:
    root = Path(__file__).resolve().parent
    input_path = root / INPUT_FILENAME
    out_dir = root / "Stage_3A_Results"
    out_dir.mkdir(parents=True, exist_ok=True)

    qc_path = out_dir / "Learning_Data_Checks.json"
    data_path = out_dir / "Learning_AB_Data.csv"
    screen_path = out_dir / "Learning_Target_Screening.csv"
    report_path = out_dir / "Stage_3A_Report_FA.txt"

    qc = {
        "phase": "Phase 3A — Frozen Phase-2 data audit and A/B learning dataset",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "fatal_error": None,
        "frozen_phase2_input": {},
        "checks": {},
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    try:
        if not input_path.exists():
            raise FileNotFoundError(
                f"Missing required input: {input_path}\n"
                "Copy the FROZEN Phase-2 Policy_Paired_Comparisons.csv into the same folder as this script."
            )

        input_sha = sha256_file(input_path)
        qc["frozen_phase2_input"] = {
            "file": str(input_path),
            "size_bytes": input_path.stat().st_size,
            "sha256": input_sha,
            "expected_sha256": FROZEN_PHASE2_SHA256,
            "hash_match": input_sha == FROZEN_PHASE2_SHA256,
        }
        if input_sha != FROZEN_PHASE2_SHA256:
            raise RuntimeError(
                "Frozen Phase-2 hash mismatch. STOP. "
                "This is not the approved Policy_Paired_Comparisons.csv."
            )

        df = pd.read_csv(input_path)

        required_identity = [
            "Global Simulation",
            "Sampling Block",
            "Row Position in Block",
            "Row Role",
            "Replaced Parameter",
            "Policy",
        ]
        required = required_identity + PARAMETERS[:]
        for m in METRICS:
            required += [
                f"Base | {m}",
                f"Policy | {m}",
                f"Absolute Improvement | {m}",
            ]

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise RuntimeError(f"Missing required column(s): {missing}")

        # ---------- Full frozen paired table structure ----------
        structure = {
            "rows_total": int(len(df)),
            "expected_rows_total": EXPECTED_TOTAL_ROWS,
            "policy_count": int(df["Policy"].nunique()),
            "policies_exact": sorted(df["Policy"].unique().tolist()) == sorted(POLICIES),
            "global_simulation_min": int(df["Global Simulation"].min()),
            "global_simulation_max": int(df["Global Simulation"].max()),
            "sampling_blocks_min": int(df["Sampling Block"].min()),
            "sampling_blocks_max": int(df["Sampling Block"].max()),
        }

        if len(df) != EXPECTED_TOTAL_ROWS:
            raise RuntimeError(f"Expected {EXPECTED_TOTAL_ROWS} rows; found {len(df)}.")
        if not structure["policies_exact"]:
            raise RuntimeError("Policy set does not match the frozen Phase-2 design.")

        per_policy_structure = {}
        for policy in POLICIES:
            p = df[df["Policy"] == policy].copy()
            if len(p) != EXPECTED_ROWS_PER_POLICY:
                raise RuntimeError(f"{policy}: expected 4096 rows, found {len(p)}.")

            global_exact = np.array_equal(
                np.sort(p["Global Simulation"].astype(int).to_numpy()),
                np.arange(1, 4097),
            )

            block_counts = p.groupby("Sampling Block").size()
            block_positions = (
                p.groupby("Sampling Block")["Row Position in Block"]
                .apply(lambda s: sorted(s.astype(int).tolist()))
            )
            positions_ok = bool(
                all(v == list(range(1, 9)) for v in block_positions.tolist())
            )

            role1 = p[p["Row Position in Block"] == 1]["Row Role"]
            role8 = p[p["Row Position in Block"] == 8]["Row Role"]

            checks = {
                "rows": int(len(p)),
                "sampling_blocks": int(p["Sampling Block"].nunique()),
                "global_simulation_sequence_exact_1_to_4096": bool(global_exact),
                "every_block_has_8_rows": bool((block_counts == 8).all()),
                "every_block_has_positions_1_to_8": positions_ok,
                "position_1_role_is_A": bool((role1 == A_ROLE).all()),
                "position_8_role_is_B": bool((role8 == B_ROLE).all()),
            }
            if not all(checks.values()):
                raise RuntimeError(f"{policy}: block/row structure failed: {checks}")
            per_policy_structure[policy] = checks

        qc["checks"]["paired_table_structure"] = structure
        qc["checks"]["per_policy_structure"] = per_policy_structure

        # ---------- Keep A and B only ----------
        ab = df[df["Row Position in Block"].isin([1, 8])].copy()

        ab_counts = {}
        for policy in POLICIES:
            p = ab[ab["Policy"] == policy]
            a_n = int((p["Row Position in Block"] == 1).sum())
            b_n = int((p["Row Position in Block"] == 8).sum())
            blocks_n = int(p["Sampling Block"].nunique())

            per_block = p.groupby("Sampling Block")["Row Position in Block"].apply(
                lambda s: sorted(s.astype(int).tolist())
            )
            exact_ab_once = bool(all(v == [1, 8] for v in per_block.tolist()))

            ab_counts[policy] = {
                "rows": int(len(p)),
                "A_rows": a_n,
                "B_rows": b_n,
                "sampling_blocks": blocks_n,
                "A_and_B_exactly_once_per_block": exact_ab_once,
            }

            if (
                len(p) != EXPECTED_AB_ROWS_PER_POLICY
                or a_n != EXPECTED_A_ROWS_PER_POLICY
                or b_n != EXPECTED_B_ROWS_PER_POLICY
                or blocks_n != EXPECTED_BLOCKS
                or not exact_ab_once
            ):
                raise RuntimeError(f"{policy}: A/B extraction structure failed.")

        if len(ab) != EXPECTED_AB_TOTAL:
            raise RuntimeError(
                f"Expected {EXPECTED_AB_TOTAL} total A/B rows; found {len(ab)}."
            )

        qc["checks"]["ab_extraction"] = {
            "rows_total": int(len(ab)),
            "rows_per_policy_expected": EXPECTED_AB_ROWS_PER_POLICY,
            "A_rows_per_policy_expected": EXPECTED_A_ROWS_PER_POLICY,
            "B_rows_per_policy_expected": EXPECTED_B_ROWS_PER_POLICY,
            "per_policy": ab_counts,
        }

        # ---------- Recompute and verify the four targets ----------
        target_checks = {}
        target_columns = []

        for metric in METRICS:
            base_col = f"Base | {metric}"
            pol_col = f"Policy | {metric}"
            frozen_col = f"Absolute Improvement | {metric}"

            # Positive = better in every target:
            # UCP: lower is better -> Base - Policy
            # Other outcomes: higher is better -> Policy - Base
            if metric.startswith("Unresolved Candidate Pool"):
                recomputed = ab[base_col].astype(float) - ab[pol_col].astype(float)
            else:
                recomputed = ab[pol_col].astype(float) - ab[base_col].astype(float)

            frozen = ab[frozen_col].astype(float)
            diff = np.abs(recomputed.to_numpy() - frozen.to_numpy())
            close = np.isclose(
                recomputed.to_numpy(),
                frozen.to_numpy(),
                atol=NUMERIC_ATOL,
                rtol=NUMERIC_RTOL,
            )

            target_checks[metric] = {
                "maximum_absolute_reproduction_difference": float(diff.max()),
                "mismatch_count": int((~close).sum()),
                "passed": bool(close.all()),
                "direction_convention": (
                    "Base - Policy (lower is better)"
                    if metric.startswith("Unresolved Candidate Pool")
                    else "Policy - Base (higher is better)"
                ),
            }
            if not close.all():
                raise RuntimeError(f"Target reproduction failed for: {metric}")

            clean_name = {
                "Unresolved Candidate Pool - Time Average": "Target | UCP Time Average Improvement",
                "Human Cognitive Evaluation Capability - Month 60": "Target | HCEC Month 60 Improvement",
                "Validated Organizational Knowledge Base - Month 60": "Target | VOKB Month 60 Improvement",
                "Active Innovation Portfolio - Month 60": "Target | AIP Month 60 Improvement",
            }[metric]

            ab[clean_name] = recomputed
            target_columns.append(clean_name)

        qc["checks"]["target_reproduction"] = target_checks

        # ---------- Predictor integrity ----------
        predictor_checks = {}
        for p in PARAMETERS:
            x = ab[p].astype(float)
            predictor_checks[p] = {
                "nan_count": int(x.isna().sum()),
                "inf_count": int(np.isinf(x.to_numpy()).sum()),
                "minimum": float(x.min()),
                "maximum": float(x.max()),
            }
            if x.isna().any() or np.isinf(x.to_numpy()).any():
                raise RuntimeError(f"Invalid predictor values detected: {p}")

        qc["checks"]["predictors"] = predictor_checks

        # ---------- Produce ML-ready table ----------
        role_short = np.where(ab["Row Position in Block"].eq(1), "A", "B")
        learning = pd.DataFrame({
            "Policy": ab["Policy"].to_numpy(),
            "Global Simulation": ab["Global Simulation"].astype(int).to_numpy(),
            "Sampling Block": ab["Sampling Block"].astype(int).to_numpy(),
            "Independent Vector": role_short,
        })
        for p in PARAMETERS:
            learning[p] = ab[p].astype(float).to_numpy()
        for t in target_columns:
            learning[t] = ab[t].astype(float).to_numpy()

        learning = learning.sort_values(
            ["Policy", "Sampling Block", "Independent Vector"],
            kind="stable",
        ).reset_index(drop=True)

        # Duplicate checks: identities should be unique.
        identity_dup = int(
            learning.duplicated(
                subset=["Policy", "Sampling Block", "Independent Vector"]
            ).sum()
        )
        if identity_dup != 0:
            raise RuntimeError("Duplicate policy/block/A-B identities detected.")

        learning.to_csv(data_path, index=False)

        # ---------- Target screening ----------
        screen_rows = []
        for policy in POLICIES:
            p = learning[learning["Policy"] == policy]
            for target in target_columns:
                x = p[target].astype(float)
                screen_rows.append({
                    "Policy": policy,
                    "Target": target,
                    "N": int(len(x)),
                    "Mean": float(x.mean()),
                    "Standard Deviation": float(x.std(ddof=1)),
                    "Minimum": float(x.min()),
                    "P05": percentile(x, 0.05),
                    "P25": percentile(x, 0.25),
                    "Median": float(x.median()),
                    "P75": percentile(x, 0.75),
                    "P95": percentile(x, 0.95),
                    "Maximum": float(x.max()),
                    "Positive Share Percent": float((x > 0).mean() * 100.0),
                    "Zero Share Percent": float((x == 0).mean() * 100.0),
                    "Negative Share Percent": float((x < 0).mean() * 100.0),
                    "Unique Values": int(x.nunique(dropna=True)),
                    "Variance": float(x.var(ddof=1)),
                })
        screening = pd.DataFrame(screen_rows)
        screening.to_csv(screen_path, index=False)

        qc["checks"]["learning_dataset"] = {
            "rows_total": int(len(learning)),
            "rows_per_policy": EXPECTED_AB_ROWS_PER_POLICY,
            "A_rows_per_policy": EXPECTED_A_ROWS_PER_POLICY,
            "B_rows_per_policy": EXPECTED_B_ROWS_PER_POLICY,
            "predictor_count": len(PARAMETERS),
            "target_count_per_policy": len(METRICS),
            "total_policy_outcome_problems": len(POLICIES) * len(METRICS),
            "duplicate_identity_rows": identity_dup,
            "train_test_split_created": False,
            "machine_learning_trained": False,
        }

        # ---------- Report ----------
        report = f"""فاز 3A — ممیزی داده و ساخت دیتاست یادگیری A/B
================================================

وضعیت: PASSED
نسخه کد: {CODE_VERSION}

ورودی منجمد فاز دوم:
{INPUT_FILENAME}

SHA-256 تاییدشده:
{input_sha}

هدف این مرحله:
- استفاده فقط از ردیف‌های مستقل A و B
- حذف ردیف‌های Hybrid از دیتاست یادگیری
- جلوگیری از استفاده زودهنگام از داده‌ها برای انتخاب مدل
- بازتولید مستقل چهار Target از مقادیر Base و Policy
- آماده‌سازی داده برای 12 مسئله پیش‌بینی:
  3 سیاست × 4 پیامد

ساختار نهایی:
- کل ردیف‌های یادگیری: {len(learning)}
- ردیف برای هر سیاست: 1024
- A برای هر سیاست: 512
- B برای هر سیاست: 512
- تعداد Predictor: 6
- تعداد Target برای هر سیاست: 4
- کل مسائل مدل‌سازی: 12

قرارداد Target:
- UCP: Base - Policy
- HCEC: Policy - Base
- VOKB: Policy - Base
- AIP: Policy - Base
در هر چهار Target، مقدار مثبت به معنی بهبود سیاست نسبت به Base است.

در این مرحله:
- هیچ Train/Test Split ساخته نشده است.
- هیچ مدل Machine Learning آموزش ندیده است.
- هیچ Hyperparameterی تنظیم نشده است.

خروجی‌ها:
- Learning_AB_Data.csv
- Learning_Target_Screening.csv
- Learning_Data_Checks.json
- Stage_3A_Report_FA.txt
"""
        report_path.write_text(report, encoding="utf-8")

        qc["outputs"] = {
            data_path.name: {
                "size_bytes": data_path.stat().st_size,
                "sha256": sha256_file(data_path),
            },
            screen_path.name: {
                "size_bytes": screen_path.stat().st_size,
                "sha256": sha256_file(screen_path),
            },
            report_path.name: {
                "size_bytes": report_path.stat().st_size,
                "sha256": sha256_file(report_path),
            },
            Path(__file__).name: {
                "size_bytes": Path(__file__).stat().st_size,
                "sha256": sha256_file(Path(__file__)),
            },
        }

        qc["overall_status"] = "PASSED"
        dump_json(qc, qc_path)

        print("=" * 64)
        print("PHASE 3A COMPLETE")
        print("=" * 64)
        print("Overall QC status: PASSED")
        print(f"Frozen Phase-2 hash: MATCH")
        print(f"Learning rows: {len(learning)}")
        print("Rows per policy: 1024 = 512 A + 512 B")
        print("Predictors: 6")
        print("Targets per policy: 4")
        print("Total modeling problems: 12")
        print("Train/test split created: NO")
        print("Machine learning trained: NO")
        print(f"Output folder: {out_dir}")

    except Exception as exc:
        qc["overall_status"] = "FAILED"
        qc["fatal_error"] = repr(exc)
        dump_json(qc, qc_path)
        print("PHASE 3A FAILED")
        print(repr(exc))
        raise


if __name__ == "__main__":
    main()
