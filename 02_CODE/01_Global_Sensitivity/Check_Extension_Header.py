from pathlib import Path

file = Path("Global_Sensitivity_Base_Extension_Export.tab")

with file.open("r", encoding="utf-8-sig", errors="replace") as f:
    header = f.readline().rstrip("\r\n")

columns = header.split("\t")

print("Number of columns:", len(columns))

print("\nFirst 25 columns:")
for i, c in enumerate(columns[:25], 1):
    print(i, "->", c)

print("\nLast 10 columns:")
for i, c in enumerate(columns[-10:], len(columns)-9):
    print(i, "->", c)