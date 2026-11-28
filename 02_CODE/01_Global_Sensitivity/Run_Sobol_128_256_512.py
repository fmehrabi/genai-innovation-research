# -*- coding: utf-8 -*-
"""
Run_Sobol_128_256_512.py

Runs Sobol first-order and total-order sensitivity analysis for the four
PRIMARY outcome metrics at 128, 256, and 512 blocks, using the exact settings
specified for this study.

It reads:
    Analysis_Results_Extension/Outcome_Metrics_4096.csv

It writes:
    Analysis_Results_Extension/Sensitivity_Indices_128_256_512.csv
    Analysis_Results_Extension/Convergence_Comparison_128_256_512.csv
    Analysis_Results_Extension/Convergence_Summary_128_256_512.csv
    Analysis_Results_Extension/Sobol_Settings_128_256_512.json

No Vensim model or simulation file is modified.
"""

from pathlib import Path
import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
from SALib.analyze import sobol


# =========================================================
# Paths
# =========================================================

root = Path(__file__).resolve().parent
results_dir = root / "Analysis_Results_Extension"
metrics_file = results_dir / "Outcome_Metrics_4096.csv"

indices_file = results_dir / "Sensitivity_Indices_128_256_512.csv"
comparison_file = results_dir / "Convergence_Comparison_128_256_512.csv"
summary_file = results_dir / "Convergence_Summary_128_256_512.csv"
settings_file = results_dir / "Sobol_Settings_128_256_512.json"


# =========================================================
# Exact study design
# =========================================================

parameter_names = [
    "Substitution Erosion Rate",
    "Capability Recovery Time",
    "Knowledge Lifetime",
    "Shortcut Evaluation Effort",
    "Innovation Maintenance Load",
    "Knowledge Capacity Gain",
]

bounds = [
    [0.4, 1.0],
    [0.25, 0.75],
    [0.25, 0.75],
    [0.2, 0.5],
    [0.25, 0.75],
    [0.25, 0.75],
]

problem = {
    "num_vars": 6,
    "names": parameter_names,
    "bounds": bounds,
}

primary_outputs = [
    "Unresolved Candidate Pool - Time Average",
    "Human Cognitive Evaluation Capability - Month 60",
    "Validated Organizational Knowledge Base - Month 60",
    "Active Innovation Portfolio - Month 60",
]

block_sizes = [128, 256, 512]
rows_per_block = 8

calc_second_order = False
num_resamples = 2000
conf_level = 0.95
seed = 20260920


# =========================================================
# Load and validate metrics
# =========================================================

print("1/5 Loading 4096-row metrics file...")

if not metrics_file.exists():
    raise FileNotFoundError(f"Missing: {metrics_file}")

df = pd.read_csv(metrics_file)

if len(df) != 4096:
    raise ValueError(f"Expected 4096 rows, found {len(df)}")

expected_sim = list(range(1, 4097))
actual_sim = df["Simulation"].astype(int).tolist()

if actual_sim != expected_sim:
    raise ValueError("Simulation ordering is not exact 1..4096.")

missing_cols = [c for c in parameter_names + primary_outputs if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

if not np.isfinite(df[primary_outputs].to_numpy(dtype=float)).all():
    raise ValueError("Non-finite values detected in primary outcome metrics.")

print("   Metrics file structure: PASSED")


# =========================================================
# Sobol analysis
# =========================================================

print("2/5 Running Sobol analysis for 128, 256, and 512 blocks...")

records = []

for output_name in primary_outputs:
    y_all = df[output_name].to_numpy(dtype=float)

    for blocks in block_sizes:
        n_rows = blocks * rows_per_block
        y = y_all[:n_rows]

        si = sobol.analyze(
            problem,
            y,
            calc_second_order=calc_second_order,
            num_resamples=num_resamples,
            conf_level=conf_level,
            print_to_console=False,
            seed=seed,
        )

        # Stable rank convention: 1 = largest index.
        s1_order = np.argsort(-np.asarray(si["S1"], dtype=float), kind="stable")
        st_order = np.argsort(-np.asarray(si["ST"], dtype=float), kind="stable")

        s1_rank = np.empty(len(parameter_names), dtype=int)
        st_rank = np.empty(len(parameter_names), dtype=int)

        s1_rank[s1_order] = np.arange(1, len(parameter_names) + 1)
        st_rank[st_order] = np.arange(1, len(parameter_names) + 1)

        for i, parameter in enumerate(parameter_names):
            records.append({
                "Output": output_name,
                "Blocks": blocks,
                "Rows Used": n_rows,
                "Parameter": parameter,
                "S1": float(si["S1"][i]),
                "S1_conf": float(si["S1_conf"][i]),
                "ST": float(si["ST"][i]),
                "ST_conf": float(si["ST_conf"][i]),
                "ST_minus_S1": float(si["ST"][i] - si["S1"][i]),
                "S1_Rank": int(s1_rank[i]),
                "ST_Rank": int(st_rank[i]),
            })

indices = pd.DataFrame(records)
indices.to_csv(indices_file, index=False)

print("   Sobol indices saved.")


# =========================================================
# Convergence comparisons
# =========================================================

print("3/5 Building 128→256 and 256→512 convergence comparisons...")

pairs = [(128, 256), (256, 512)]
comparison_records = []

for output_name in primary_outputs:
    for old_blocks, new_blocks in pairs:
        old = (
            indices[
                (indices["Output"] == output_name)
                & (indices["Blocks"] == old_blocks)
            ]
            .set_index("Parameter")
            .loc[parameter_names]
        )

        new = (
            indices[
                (indices["Output"] == output_name)
                & (indices["Blocks"] == new_blocks)
            ]
            .set_index("Parameter")
            .loc[parameter_names]
        )

        for parameter in parameter_names:
            comparison_records.append({
                "Output": output_name,
                "Comparison": f"{old_blocks}->{new_blocks}",
                "Old Blocks": old_blocks,
                "New Blocks": new_blocks,
                "Parameter": parameter,

                "S1_Old": float(old.loc[parameter, "S1"]),
                "S1_New": float(new.loc[parameter, "S1"]),
                "Delta_S1": float(new.loc[parameter, "S1"] - old.loc[parameter, "S1"]),
                "Abs_Delta_S1": float(abs(new.loc[parameter, "S1"] - old.loc[parameter, "S1"])),

                "ST_Old": float(old.loc[parameter, "ST"]),
                "ST_New": float(new.loc[parameter, "ST"]),
                "Delta_ST": float(new.loc[parameter, "ST"] - old.loc[parameter, "ST"]),
                "Abs_Delta_ST": float(abs(new.loc[parameter, "ST"] - old.loc[parameter, "ST"])),

                "S1_conf_Old": float(old.loc[parameter, "S1_conf"]),
                "S1_conf_New": float(new.loc[parameter, "S1_conf"]),
                "Delta_S1_conf": float(new.loc[parameter, "S1_conf"] - old.loc[parameter, "S1_conf"]),

                "ST_conf_Old": float(old.loc[parameter, "ST_conf"]),
                "ST_conf_New": float(new.loc[parameter, "ST_conf"]),
                "Delta_ST_conf": float(new.loc[parameter, "ST_conf"] - old.loc[parameter, "ST_conf"]),

                "S1_Rank_Old": int(old.loc[parameter, "S1_Rank"]),
                "S1_Rank_New": int(new.loc[parameter, "S1_Rank"]),
                "S1_Rank_Changed": bool(
                    old.loc[parameter, "S1_Rank"] != new.loc[parameter, "S1_Rank"]
                ),

                "ST_Rank_Old": int(old.loc[parameter, "ST_Rank"]),
                "ST_Rank_New": int(new.loc[parameter, "ST_Rank"]),
                "ST_Rank_Changed": bool(
                    old.loc[parameter, "ST_Rank"] != new.loc[parameter, "ST_Rank"]
                ),
            })

comparison = pd.DataFrame(comparison_records)
comparison.to_csv(comparison_file, index=False)


# =========================================================
# Compact convergence summary
# =========================================================

print("4/5 Building compact convergence summary...")

summary_records = []

for output_name in primary_outputs:
    for old_blocks, new_blocks in pairs:
        sub = comparison[
            (comparison["Output"] == output_name)
            & (comparison["Old Blocks"] == old_blocks)
            & (comparison["New Blocks"] == new_blocks)
        ]

        summary_records.append({
            "Output": output_name,
            "Comparison": f"{old_blocks}->{new_blocks}",
            "Max_Abs_Delta_S1": float(sub["Abs_Delta_S1"].max()),
            "Max_Abs_Delta_ST": float(sub["Abs_Delta_ST"].max()),
            "Mean_Abs_Delta_S1": float(sub["Abs_Delta_S1"].mean()),
            "Mean_Abs_Delta_ST": float(sub["Abs_Delta_ST"].mean()),
            "S1_Rank_Changes": int(sub["S1_Rank_Changed"].sum()),
            "ST_Rank_Changes": int(sub["ST_Rank_Changed"].sum()),
            "Mean_S1_conf_Old": float(sub["S1_conf_Old"].mean()),
            "Mean_S1_conf_New": float(sub["S1_conf_New"].mean()),
            "Mean_ST_conf_Old": float(sub["ST_conf_Old"].mean()),
            "Mean_ST_conf_New": float(sub["ST_conf_New"].mean()),
        })

summary = pd.DataFrame(summary_records)
summary.to_csv(summary_file, index=False)


# =========================================================
# Settings / provenance
# =========================================================

print("5/5 Writing Sobol settings and provenance...")

settings = {
    "analysis": "Sobol first-order and total-order sensitivity analysis",
    "design": {
        "parameters": parameter_names,
        "bounds": bounds,
        "rows_per_block": rows_per_block,
        "block_sizes_analyzed": block_sizes,
        "total_rows_available": 4096,
        "calc_second_order": calc_second_order,
    },
    "estimation": {
        "num_resamples": num_resamples,
        "conf_level": conf_level,
        "seed": seed,
        "confidence_columns_interpretation":
            "SALib S1_conf and ST_conf are reported as 95% confidence half-widths.",
    },
    "primary_outputs": primary_outputs,
    "input_file": str(metrics_file),
    "output_files": {
        "indices": str(indices_file),
        "comparison": str(comparison_file),
        "summary": str(summary_file),
    },
    "versions": {
        "python": sys.version,
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scipy": version("scipy"),
        "SALib": version("SALib"),
    },
    "interpretation_note":
        "Doubling the number of blocks does not by itself prove convergence. "
        "Convergence assessment must consider index stability, ranking stability, "
        "and uncertainty changes, especially from 256 to 512 blocks.",
}

settings_file.write_text(
    json.dumps(settings, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print()
print("===========================================")
print("SOBOL 128 / 256 / 512 COMPLETE")
print("===========================================")
print("Created:")
print(" -", indices_file)
print(" -", comparison_file)
print(" -", summary_file)
print(" -", settings_file)
print()
print("IMPORTANT: No convergence conclusion has been made automatically.")
