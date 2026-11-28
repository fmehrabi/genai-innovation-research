"""Extend the existing scrambled Sobol pick-freeze design from 256 to 512 blocks.

IMPORTANT:
- Uses the same seed and parameter order as Sensitivity_Design.json.
- First regenerates the full 512-block sequence.
- Verifies that rows 1..2048 are numerically EXACTLY identical to the prior
  Global_Sensitivity_Samples.tab.
- If they do not match, the script STOPS and writes no replacement sample.
- Only blocks 257..512 (2048 new rows) are written for Vensim.
"""

from pathlib import Path
import csv, json, hashlib, sys
import numpy as np
import scipy
from scipy.stats import qmc

folder = Path(__file__).resolve().parent

design = json.loads((folder / "Sensitivity_Design.json").read_text(encoding="utf-8"))
parameters = design["parameters"]
names = [p["name"] for p in parameters]
count = len(parameters)
seed = int(design["seed"])

old_path = folder / "Global_Sensitivity_Samples.tab"
old = np.loadtxt(old_path, delimiter="\t", skiprows=1)

base = qmc.Sobol(
    d=2 * count,
    scramble=True,
    seed=seed
).random_base2(9)

lower = np.array([p["minimum"] for p in parameters], dtype=float)
upper = np.array([p["maximum"] for p in parameters], dtype=float)

first = lower + base[:, :count] * (upper - lower)
second = lower + base[:, count:] * (upper - lower)

rows = []
mapping = []

for block in range(512):
    rows.append(first[block].copy())
    mapping.append((block + 1, "First independent vector", ""))

    for j in range(count):
        hybrid = first[block].copy()
        hybrid[j] = second[block, j]
        rows.append(hybrid)
        mapping.append((block + 1, "Single parameter replacement", names[j]))

    rows.append(second[block].copy())
    mapping.append((block + 1, "Second independent vector", ""))

rows = np.asarray(rows, dtype=float)

assert rows.shape == (4096, 6)
assert old.shape == (2048, 6)

max_diff = float(np.max(np.abs(rows[:2048] - old)))
if not np.array_equal(rows[:2048], old):
    raise RuntimeError(
        "STOP: first 2048 rows do not match prior samples. "
        f"Maximum absolute difference = {max_diff}"
    )

for block in range(512):
    A = first[block]
    B = second[block]
    start = block * 8
    assert np.array_equal(rows[start], A)
    for j in range(count):
        expected = A.copy()
        expected[j] = B[j]
        assert np.array_equal(rows[start + 1 + j], expected)
    assert np.array_equal(rows[start + 7], B)

extension = rows[2048:]
assert extension.shape == (2048, 6)
assert np.isfinite(extension).all()
assert np.all(extension >= lower)
assert np.all(extension <= upper)

sample_out = folder / "Global_Sensitivity_Samples_Extension.tab"
with sample_out.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(names)
    w.writerows([[format(x, ".17g") for x in row] for row in extension])

map_out = folder / "Simulation_Row_Map_Extension.tab"
with map_out.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow([
        "Local Simulation Number",
        "Global Simulation Number",
        "Sampling Block",
        "Row Role",
        "Replaced Parameter",
    ])
    for local_idx in range(1, 2049):
        global_idx = 2048 + local_idx
        block, role, replaced = mapping[global_idx - 1]
        w.writerow([local_idx, global_idx, block, role, replaced])

verification = {
    "seed": seed,
    "parameter_count": count,
    "full_blocks": 512,
    "full_rows_if_combined": 4096,
    "extension_blocks": [257, 512],
    "extension_rows": 2048,
    "local_simulation_ids": [1, 2048],
    "global_simulation_ids": [2049, 4096],
    "first_2048_rows_numeric_identical_to_previous": True,
    "maximum_absolute_difference_first_2048": max_diff,
    "hybrid_row_structure_verified": True,
    "all_extension_values_within_bounds": True,
    "python": sys.version,
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "previous_sample_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
    "extension_sample_sha256": hashlib.sha256(sample_out.read_bytes()).hexdigest(),
}

(folder / "Extension_Generation_Verification.json").write_text(
    json.dumps(verification, indent=2),
    encoding="utf-8"
)

print("VERIFIED: first 2048 rows exactly match the previous design.")
print("Maximum absolute difference:", max_diff)
print("Generated 2048 extension rows for blocks 257..512.")
