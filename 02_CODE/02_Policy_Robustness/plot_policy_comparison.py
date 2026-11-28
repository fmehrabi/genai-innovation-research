from pathlib import Path
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

# =========================================================
# SETTINGS
# =========================================================

folder_path = str(Path(__file__).resolve().parent)
output_base = os.path.join(folder_path, "Figure_Policy_Comparison_2x2")

figure_title = "System Behavior under Baseline and Alternative Policy Interventions"

# اگر فونت‌های مدرن روی سیستم نصب باشند، اولین مورد موجود انتخاب می‌شود
preferred_fonts = [
    "Inter",
    "Aptos",
    "Segoe UI",
    "Arial",
    "Calibri",
    "DejaVu Sans"
]

# رنگ‌های نهایی خطوط
series_colors = {
    "Base Run": "#1F3A5F",                    # dark navy
    "Adaptive Admission Control": "#E754A6", # soft magenta
    "Protected Evaluation": "#E76F51",       # soft warm orange-red
    "Additional Training Time": "#66A9FF"    # pastel blue
}

# ترتیب نمایش در legend
series_order = [
    "Base Run",
    "Adaptive Admission Control",
    "Protected Evaluation",
    "Additional Training Time"
]

# فایل‌ها و عنوان پنل‌ها
file_to_title = {
    "Unresolved Candidate Pool.txt": "Unresolved Candidate Pool",
    "Human Cognitive Evaluation Capability.txt": "Human Cognitive Evaluation Capability",
    "Validated Organizational Knowledge Base.txt": "Validated Organizational Knowledge Base",
    "Active Innovation Portfolio.txt": "Active Innovation Portfolio"
}

panel_labels = ["A", "B", "C", "D"]


# =========================================================
# FONT SETUP
# =========================================================

available_fonts = {f.name for f in fm.fontManager.ttflist}
chosen_font = None
for f in preferred_fonts:
    if f in available_fonts:
        chosen_font = f
        break

if chosen_font is None:
    chosen_font = "DejaVu Sans"

plt.rcParams["font.family"] = chosen_font
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["axes.titlecolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
plt.rcParams["axes.edgecolor"] = "black"


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def normalize_text(text):
    """Normalize text for robust matching."""
    text = str(text).strip().lower()
    text = re.sub(r"[\(\)\[\]\{\}\-_/\\,.;:]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def detect_series_name(column_name):
    """Map raw column names to standard series names."""
    n = normalize_text(column_name)

    if "additional training time" in n:
        return "Additional Training Time"
    elif "protected evaluation" in n:
        return "Protected Evaluation"
    elif "adaptive admission control" in n:
        return "Adaptive Admission Control"
    elif "base run" in n:
        return "Base Run"
    else:
        return None


def read_policy_file(file_path):
    """
    Read txt file robustly and return a clean dataframe with columns:
    Time, Base Run, Adaptive Admission Control, Protected Evaluation, Additional Training Time
    """
    # تلاش اول: تشخیص خودکار جداکننده
    try:
        df = pd.read_csv(file_path, sep=None, engine="python")
    except Exception:
        # تلاش دوم: تب
        df = pd.read_csv(file_path, sep="\t", engine="python")

    # اگر همه‌چیز در یک ستون افتاده باشد، دوباره با تب بخوان
    if df.shape[1] == 1:
        df = pd.read_csv(file_path, sep="\t", engine="python")

    # پاکسازی نام ستون‌ها
    df.columns = [str(c).strip() for c in df.columns]

    # حذف ستون‌های کاملاً خالی
    df = df.dropna(axis=1, how="all")

    # پیدا کردن ستون زمان
    time_col = None
    for col in df.columns:
        if "time" in normalize_text(col):
            time_col = col
            break

    if time_col is None:
        # اگر پیدا نشد، فرض می‌کنیم ستون اول زمان است
        time_col = df.columns[0]

    cleaned = pd.DataFrame()
    cleaned["Time"] = pd.to_numeric(df[time_col], errors="coerce")

    # پیدا کردن ستون‌های سناریو
    found_series = {}
    for col in df.columns:
        if col == time_col:
            continue
        std_name = detect_series_name(col)
        if std_name is not None:
            found_series[std_name] = pd.to_numeric(df[col], errors="coerce")

    # بررسی کامل بودن سناریوها
    missing = [s for s in series_order if s not in found_series]
    if missing:
        raise ValueError(
            f"Missing expected series in file:\n{file_path}\nMissing: {missing}\nAvailable columns: {list(df.columns)}"
        )

    for s in series_order:
        cleaned[s] = found_series[s]

    # حذف ردیف‌های بدون زمان
    cleaned = cleaned.dropna(subset=["Time"]).reset_index(drop=True)

    return cleaned


# =========================================================
# MAIN
# =========================================================

# بررسی وجود فایل‌ها
for filename in file_to_title.keys():
    full_path = os.path.join(folder_path, filename)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"File not found:\n{full_path}")

# ساخت Figure
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
axes = axes.flatten()

legend_handles = {}

for i, (filename, panel_title) in enumerate(file_to_title.items()):
    ax = axes[i]
    file_path = os.path.join(folder_path, filename)
    df = read_policy_file(file_path)

    # رسم خطوط
    for series in series_order:
        line, = ax.plot(
            df["Time"],
            df[series],
            label=series,
            color=series_colors[series],
            linewidth=2.2
        )
        if series not in legend_handles:
            legend_handles[series] = line

    # عنوان پنل
    ax.set_title(panel_title, fontsize=12.5, pad=10, weight="semibold")

    # برچسب پنل
    ax.text(
        0.01, 0.98, panel_labels[i],
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=12.5, fontweight="bold", color="black"
    )

    # محور‌ها
    ax.set_xlabel("Time (Month)", fontsize=10.5)
    if panel_title == "Unresolved Candidate Pool":
        ax.set_ylabel("Candidates", fontsize=10.5)
    elif panel_title == "Human Cognitive Evaluation Capability":
        ax.set_ylabel("Capability", fontsize=10.5)
    elif panel_title == "Validated Organizational Knowledge Base":
        ax.set_ylabel("Knowledge", fontsize=10.5)
    elif panel_title == "Active Innovation Portfolio":
        ax.set_ylabel("Innovation", fontsize=10.5)
    else:
        ax.set_ylabel("Value", fontsize=10.5)

    # Grid سبک
    ax.grid(True, which="major", linestyle="-", linewidth=0.5, alpha=0.18, color="black")

    # قاب‌ها
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")

    # بازه محور x
    try:
        xmin = df["Time"].min()
        xmax = df["Time"].max()
        ax.set_xlim(xmin, xmax)
    except Exception:
        pass

    # تیک‌ها
    ax.tick_params(axis="both", labelsize=9.5, width=0.7)

# عنوان کلی
fig.suptitle(figure_title, fontsize=15, fontweight="semibold", y=0.98)

# legend مشترک
fig.legend(
    [legend_handles[s] for s in series_order],
    series_order,
    loc="lower center",
    ncol=4,
    frameon=False,
    fontsize=10,
    bbox_to_anchor=(0.5, 0.02),
    handlelength=3.0,
    columnspacing=1.8
)

# فاصله‌ها
plt.subplots_adjust(
    left=0.08,
    right=0.985,
    top=0.92,
    bottom=0.12,
    wspace=0.18,
    hspace=0.24
)

# ذخیره خروجی‌ها
png_path = output_base + ".png"
pdf_path = output_base + ".pdf"
svg_path = output_base + ".svg"

fig.savefig(png_path, dpi=1000, bbox_inches="tight", facecolor="white")
fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
fig.savefig(svg_path, bbox_inches="tight", facecolor="white")

plt.show()

print("Done.")
print("Font used:", chosen_font)
print("Saved files:")
print(png_path)
print(pdf_path)
print(svg_path)