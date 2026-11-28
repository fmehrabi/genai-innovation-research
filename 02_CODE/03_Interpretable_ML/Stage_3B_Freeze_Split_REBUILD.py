#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Phase 3B — Frozen grouped development/internal-test split
Code version: 3B.2.0-REBUILD

This stage:
- reads ONLY the validated Stage 3A learning dataset,
- verifies exact file hashes,
- freezes a block-grouped split,
- keeps A and B from the same Sampling Block together,
- uses the same block split for all three policies and all four targets,
- does NOT use any outcome/target values to construct the split,
- does NOT fit any machine-learning model.

Expected project structure
--------------------------
03_Phase3_Interpretable_ML/
├── 02_Data_Audit/
│   └── Stage_3A_Results/
│       ├── Learning_AB_Data.csv
│       └── Learning_Data_Checks.json
└── 03_Grouped_Split/
    └── Stage_3B_Freeze_Split_REBUILD.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_VERSION = "3B.2.0-REBUILD"

SEED = 20260921
N_BLOCKS = 512
N_TEST_BLOCKS = 102
N_DEV_BLOCKS = 410

EXPECTED_LEARNING_SHA256 = (
    "1f2cd2cf629b528f6d8397ee27247fcdc63fc0c9ec9213549ff4fbe14d6d12ab"
)
EXPECTED_STAGE3A_QC_SHA256 = (
    "cdc5e67eab6f10a34e71d38444a03bff5ac5ba978f494ee49899bea5c193ea8a"
)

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

TARGETS = [
    "Target | UCP Time Average Improvement",
    "Target | HCEC Month 60 Improvement",
    "Target | VOKB Month 60 Improvement",
    "Target | AIP Month 60 Improvement",
]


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


def main() -> None:
    stage_dir = Path(__file__).resolve().parent
    project_root = stage_dir.parent

    stage3a_dir = project_root / "02_Data_Audit" / "Stage_3A_Results"
    learning_path = stage3a_dir / "Learning_AB_Data.csv"
    stage3a_qc_path = stage3a_dir / "Learning_Data_Checks.json"

    out_dir = stage_dir / "Stage_3B_Results"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_path = out_dir / "Learning_Data_Split.csv"
    protocol_path = out_dir / "Learning_Protocol.json"
    checks_path = out_dir / "Stage_3B_Split_Checks.json"
    report_path = out_dir / "Stage_3B_Report_FA.txt"

    qc = {
        "phase": "Phase 3B — Frozen grouped development/internal-test split",
        "code_version": CODE_VERSION,
        "overall_status": "IN_PROGRESS",
        "fatal_error": None,
        "versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "inputs": {},
        "checks": {},
    }

    try:
        # ------------------------------------------------------------
        # 1. Required files and exact provenance
        # ------------------------------------------------------------
        for path in [learning_path, stage3a_qc_path]:
            if not path.exists():
                raise FileNotFoundError(f"Required Stage 3A file not found: {path}")

        learning_sha = sha256_file(learning_path)
        qc_sha = sha256_file(stage3a_qc_path)

        qc["inputs"]["Learning_AB_Data.csv"] = {
            "path": str(learning_path),
            "size_bytes": learning_path.stat().st_size,
            "sha256": learning_sha,
            "expected_sha256": EXPECTED_LEARNING_SHA256,
            "hash_match": learning_sha == EXPECTED_LEARNING_SHA256,
        }
        qc["inputs"]["Learning_Data_Checks.json"] = {
            "path": str(stage3a_qc_path),
            "size_bytes": stage3a_qc_path.stat().st_size,
            "sha256": qc_sha,
            "expected_sha256": EXPECTED_STAGE3A_QC_SHA256,
            "hash_match": qc_sha == EXPECTED_STAGE3A_QC_SHA256,
        }

        if learning_sha != EXPECTED_LEARNING_SHA256:
            raise RuntimeError(
                "Learning_AB_Data.csv hash mismatch. STOP: Stage 3A frozen data changed."
            )
        if qc_sha != EXPECTED_STAGE3A_QC_SHA256:
            raise RuntimeError(
                "Learning_Data_Checks.json hash mismatch. STOP: Stage 3A QC changed."
            )

        stage3a_qc = json.loads(stage3a_qc_path.read_text(encoding="utf-8"))
        if stage3a_qc.get("overall_status") != "PASSED":
            raise RuntimeError("Stage 3A QC status is not PASSED.")

        # ------------------------------------------------------------
        # 2. Pre-split structure re-verification
        # ------------------------------------------------------------
        df = pd.read_csv(learning_path)

        required = [
            "Policy",
            "Global Simulation",
            "Sampling Block",
            "Independent Vector",
            *PARAMETERS,
            *TARGETS,
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise RuntimeError(f"Missing required learning column(s): {missing}")

        if len(df) != 3072:
            raise RuntimeError(f"Expected 3072 rows, found {len(df)}.")

        if sorted(df["Policy"].unique().tolist()) != sorted(POLICIES):
            raise RuntimeError("Policy set mismatch.")

        if set(df["Independent Vector"].unique()) != {"A", "B"}:
            raise RuntimeError("Independent Vector must contain exactly A and B.")

        if int(df["Sampling Block"].nunique()) != N_BLOCKS:
            raise RuntimeError("Expected exactly 512 Sampling Blocks.")

        if df.duplicated(["Policy", "Sampling Block", "Independent Vector"]).any():
            raise RuntimeError("Duplicate Policy × Sampling Block × A/B identity found.")

        ab_structure_ok = True
        per_policy_pre = {}
        for policy in POLICIES:
            p = df[df["Policy"] == policy].copy()
            block_ab = p.groupby("Sampling Block")["Independent Vector"].apply(
                lambda s: sorted(s.tolist())
            )
            exact = bool(all(v == ["A", "B"] for v in block_ab.tolist()))
            ab_structure_ok = ab_structure_ok and exact
            per_policy_pre[policy] = {
                "rows": int(len(p)),
                "blocks": int(p["Sampling Block"].nunique()),
                "A_rows": int((p["Independent Vector"] == "A").sum()),
                "B_rows": int((p["Independent Vector"] == "B").sum()),
                "A_and_B_exactly_once_per_block": exact,
            }

        if not ab_structure_ok:
            raise RuntimeError("A/B pairing structure failed before split.")

        numeric = df[PARAMETERS + TARGETS].to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise RuntimeError("NaN or infinite values detected in predictors/targets.")

        qc["checks"]["pre_split_structure"] = {
            "rows_total": int(len(df)),
            "policy_count": int(df["Policy"].nunique()),
            "sampling_blocks": int(df["Sampling Block"].nunique()),
            "A_and_B_exactly_once_per_policy_block": bool(ab_structure_ok),
            "per_policy": per_policy_pre,
        }

        # ------------------------------------------------------------
        # 3. Outcome-blind grouped split
        # ------------------------------------------------------------
        # IMPORTANT:
        # The split is generated ONLY from block IDs and the frozen seed.
        # No predictor or target values enter this construction.
        blocks = np.arange(1, N_BLOCKS + 1, dtype=int)
        rng = np.random.default_rng(SEED)
        permuted_blocks = rng.permutation(blocks)

        test_blocks = np.sort(permuted_blocks[:N_TEST_BLOCKS])
        dev_blocks = np.sort(permuted_blocks[N_TEST_BLOCKS:])

        if len(test_blocks) != N_TEST_BLOCKS or len(dev_blocks) != N_DEV_BLOCKS:
            raise RuntimeError("Incorrect number of development/test blocks.")
        if len(set(test_blocks).intersection(set(dev_blocks))) != 0:
            raise RuntimeError("Development/test block overlap detected.")
        if set(test_blocks).union(set(dev_blocks)) != set(blocks):
            raise RuntimeError("Development/test blocks do not cover all 512 blocks.")

        split_df = pd.DataFrame(
            {
                "Sampling Block": blocks,
                "Split": np.where(
                    np.isin(blocks, test_blocks),
                    "Internal Test",
                    "Development",
                ),
            }
        )
        split_df.to_csv(split_path, index=False)

        # ------------------------------------------------------------
        # 4. Verify row counts and zero A/B leakage
        # ------------------------------------------------------------
        joined = df.merge(split_df, on="Sampling Block", how="left", validate="many_to_one")
        if joined["Split"].isna().any():
            raise RuntimeError("Some learning rows were not assigned a split.")

        per_policy_split = {}
        for policy in POLICIES:
            p = joined[joined["Policy"] == policy]
            dev = p[p["Split"] == "Development"]
            test = p[p["Split"] == "Internal Test"]

            dev_blocks_obs = set(dev["Sampling Block"].astype(int))
            test_blocks_obs = set(test["Sampling Block"].astype(int))

            leakage = bool(dev_blocks_obs.intersection(test_blocks_obs))

            per_policy_split[policy] = {
                "Development rows": int(len(dev)),
                "Internal test rows": int(len(test)),
                "Development blocks": int(len(dev_blocks_obs)),
                "Internal test blocks": int(len(test_blocks_obs)),
                "A/B leakage detected": leakage,
            }

            if len(dev) != 820:
                raise RuntimeError(f"{policy}: expected 820 development rows.")
            if len(test) != 204:
                raise RuntimeError(f"{policy}: expected 204 internal-test rows.")
            if len(dev_blocks_obs) != N_DEV_BLOCKS:
                raise RuntimeError(f"{policy}: development block count mismatch.")
            if len(test_blocks_obs) != N_TEST_BLOCKS:
                raise RuntimeError(f"{policy}: internal-test block count mismatch.")
            if leakage:
                raise RuntimeError(f"{policy}: Sampling Block leakage detected.")

        qc["checks"]["frozen_split"] = {
            "random_seed": SEED,
            "random_generator": "numpy.random.default_rng / PCG64",
            "selection_algorithm": (
                "Permutation of integer Sampling Blocks 1..512; "
                "first 102 permuted blocks = Internal Test; remaining 410 = Development"
            ),
            "development_blocks": N_DEV_BLOCKS,
            "internal_test_blocks": N_TEST_BLOCKS,
            "development_rows_per_policy": 820,
            "internal_test_rows_per_policy": 204,
            "block_overlap": 0,
            "all_512_blocks_covered": True,
            "same_split_used_for_all_policies": True,
            "same_split_used_for_all_targets": True,
            "outcomes_used_to_construct_split": False,
            "predictors_used_to_construct_split": False,
            "per_policy": per_policy_split,
            "internal_test_block_ids": [int(x) for x in test_blocks.tolist()],
        }

        # ------------------------------------------------------------
        # 5. Freeze modeling protocol BEFORE any model fitting
        # ------------------------------------------------------------
        protocol = {
            "phase": "Phase 3 modeling protocol frozen before model fitting",
            "protocol_version": "3B-PROTOCOL-2.0",
            "data": {
                "rows_total": 3072,
                "policies": POLICIES,
                "predictors": PARAMETERS,
                "targets": TARGETS,
                "problems": 12,
                "target_orientation": "Positive always means policy improvement vs Base",
            },
            "split": {
                "group_variable": "Sampling Block",
                "development_blocks": N_DEV_BLOCKS,
                "internal_test_blocks": N_TEST_BLOCKS,
                "development_rows_per_policy": 820,
                "internal_test_rows_per_policy": 204,
                "seed": SEED,
                "internal_test_is_untouched_until_final_internal_evaluation": True,
            },
            "development_resampling": {
                "method": "5-fold GroupKFold",
                "group_variable": "Sampling Block",
                "only_development_data_used": True,
            },
            "models": {
                "benchmark": "Median constant prediction computed within each training fold",
                "linear_model": "Ordinary least squares Linear Regression",
                "linear_scaling": (
                    "StandardScaler fitted within each development training fold; "
                    "report standardized and raw-scale coefficient interpretations"
                ),
                "tree_model": "Shallow Regression Tree",
                "tree_hyperparameter_grid": {
                    "max_depth": [1, 2, 3],
                    "min_samples_leaf_fraction": [0.05, 0.10],
                },
                "tree_selection": (
                    "Development-only 5-fold grouped cross-validation; "
                    "primary metric MAE; one-standard-error rule favoring the simpler tree"
                ),
                "family_selection_before_internal_test": False,
                "interpret_both_linear_and_tree": True,
            },
            "metrics": {
                "primary": "Mean Absolute Error (MAE)",
                "secondary": [
                    "Root Mean Squared Error (RMSE)",
                    "R-squared",
                    "Median Absolute Error",
                ],
                "metrics_evaluated_separately_for_each_policy_target_problem": True,
            },
            "guardrails": {
                "no_internal_test_use_for_tree_tuning": True,
                "no_internal_test_use_for_feature_selection": True,
                "no_target_transform_selected_from_internal_test": True,
                "no_policy_outcome_problem_dropped_based_on_internal_test": True,
                "no_external_validation_used_for_retuning": True,
            },
        }
        dump_json(protocol, protocol_path)

        # ------------------------------------------------------------
        # 6. Final QC + provenance
        # ------------------------------------------------------------
        qc["outputs"] = {
            split_path.name: {
                "size_bytes": split_path.stat().st_size,
                "sha256": sha256_file(split_path),
            },
            protocol_path.name: {
                "size_bytes": protocol_path.stat().st_size,
                "sha256": sha256_file(protocol_path),
            },
            Path(__file__).name: {
                "size_bytes": Path(__file__).stat().st_size,
                "sha256": sha256_file(Path(__file__)),
            },
        }

        qc["overall_status"] = "PASSED"
        dump_json(qc, checks_path)

        report = f"""فاز 3B — فریز Split گروه‌بندی‌شده
===================================

وضعیت: PASSED
نسخه کد: {CODE_VERSION}

این مرحله هیچ مدل یادگیری ماشین آموزش نداده است.

Split:
- Sampling Block کل: 512
- Development: 410 Block
- Internal Test: 102 Block
- Development برای هر Policy: 820 ردیف
- Internal Test برای هر Policy: 204 ردیف
- A/B leakage: صفر
- هم‌پوشانی Block بین Development و Internal Test: صفر
- یک Split مشترک برای هر 3 Policy و هر 4 Target

قاعده مهم:
A و B متعلق به یک Sampling Block هرگز بین Development و Internal Test جدا نشده‌اند.

ساخت Split:
- Seed = {SEED}
- فقط شناسه Sampling Block در ساخت Split استفاده شده است.
- هیچ Predictor یا Target در انتخاب Development/Test دخالت نداشته است.

پروتکل مدل‌سازی نیز قبل از آموزش مدل فریز شد:
- 12 مسئله: 3 Policy × 4 Target
- Benchmark: Median
- Linear Regression
- Shallow Regression Tree
- تنظیم Tree فقط روی Development
- 5-fold GroupKFold بر اساس Sampling Block
- معیار اصلی: MAE
- Internal Test تا ارزیابی نهایی داخلی دست‌نخورده می‌ماند.
"""
        report_path.write_text(report, encoding="utf-8")

        print("=" * 68)
        print("PHASE 3B COMPLETE")
        print("=" * 68)
        print("Overall QC status: PASSED")
        print(f"Development blocks: {N_DEV_BLOCKS}")
        print(f"Internal-test blocks: {N_TEST_BLOCKS}")
        print("Development rows per policy: 820")
        print("Internal-test rows per policy: 204")
        print("Block overlap: 0")
        print("A/B leakage: 0")
        print("Targets used to create split: NO")
        print("Predictors used to create split: NO")
        print("Machine learning trained: NO")
        print(f"Output folder: {out_dir}")

    except Exception as exc:
        qc["overall_status"] = "FAILED"
        qc["fatal_error"] = repr(exc)
        dump_json(qc, checks_path)
        print("PHASE 3B FAILED")
        print(repr(exc))
        raise


if __name__ == "__main__":
    main()
