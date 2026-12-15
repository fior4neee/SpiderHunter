"""Iteration 1 structure (matplotlib). Run: python3 draw_iteration1.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "svg.fonttype": "path"})
NAVY, GREEN, ORANGE, GREY = "#003070", "#6E9A0E", "#C05A00", "#5B6B80"
fig = plt.figure(figsize=(16, 8.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 160), ylim=(0, 84)); ax.axis("off")

def box(x, y, w, h, fc="white", ec=NAVY, lw=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=lw))
def text(x, y, s, size=16, color=NAVY, weight="normal", ha="left"):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va="center")
def arrow(a, b, color=NAVY, lw=3, style="arc3"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=24, lw=lw, color=color, shrinkA=0, shrinkB=0, connectionstyle=style))

# --- three stages of one rollout
stages = [
    ("1", "Xây dựng bộ nhớ", [("Câu hỏi bị ẩn", ORANGE), ("Khám phá CSDL", NAVY), ("Lưu kiến thức quy trình", NAVY)]),
    ("2", "Quản lý ngữ cảnh", [("Thấy câu hỏi", NAVY), ("Thêm 4 tin nhắn gây nhiễu", ORANGE), ("Lọc hoặc tóm tắt ngữ cảnh", NAVY)]),
    ("3", "Giải bài toán", [("Truy xuất bộ nhớ", NAVY), ("Viết và chạy SQL", NAVY), ("Ghi result.csv", NAVY)]),
]
X, W = [2, 57.5, 113], 45
text(2, 80.5, "Một rollout", 19, weight="bold")
text(158, 80.5, "mỗi giai đoạn tối đa 30 bước", 15, GREY, ha="right")
for x, (n, title, items) in zip(X, stages):
    box(x, 50, W, 27)
    ax.scatter(x + 4.5, 72, s=900, color=NAVY, zorder=3)
    text(x + 4.5, 71.9, n, 18, "white", "bold", "center")
    text(x + 8.8, 72, title, 18.5, weight="bold")
    for i, (s, c) in enumerate(items):
        y = 65 - 5.2 * i
        ax.scatter(x + 4.5, y, s=45, color=c, zorder=3)
        text(x + 7, y, s, 16, c, "bold" if c == ORANGE else "normal")
for x, s, c in ((47, "Xoá", ORANGE), (102.5, "Giữ", NAVY)):
    arrow((x + .6, 60), (x + 9.9, 60), c)
    text(x + 5.2, 66.3, s, 15, c, "bold", "center"); text(x + 5.2, 63.3, "ngữ cảnh", 12.5, c, ha="center")

# --- long-term memory
box(2, 32, 156, 9, "#EEF5DC", GREEN, 2.5)
text(80, 36.5, "Bộ nhớ dài hạn  (giữ lại qua các giai đoạn và các bài toán)", 18, weight="bold", ha="center")
arrow((24.5, 49.6), (24.5, 41.5), GREEN); text(26.5, 45.5, "ghi", 16, GREEN, "bold")
arrow((135.5, 41.4), (135.5, 49.5), GREEN); text(137.5, 45.5, "đọc", 16, GREEN, "bold")

# --- training loop
text(2, 26.5, "Huấn luyện sau mỗi bài toán", 19, weight="bold")
steps = [("8 rollout", "chạy song song"), ("Phần thưởng", "đúng/sai, ngữ cảnh,\nbộ nhớ"),
         ("Lợi thế", "so với trung bình\ncủa nhóm"), ("Chọn 32 bước", "10 bước cuối\n22 bộ nhớ/ngữ cảnh"),
         ("Cập nhật LoRA", "GRPO,\n2 bước tối ưu")]
w, gap = 27.2, 5
for i, (a, b) in enumerate(steps):
    x = 2 + i * (w + gap)
    box(x, 8, w, 14.5, "#EAF0F8")
    text(x + w / 2, 18.8, a, 16.5, weight="bold", ha="center")
    text(x + w / 2, 12.7, b, 13.5, ha="center")
    if i < 4: arrow((x + w + .3, 15.2), (x + w + gap - .3, 15.2))
ax.plot([144.4, 144.4, 15.6], [7.7, 3.2, 3.2], color=NAVY, lw=3, solid_joinstyle="round")
arrow((15.6, 3.2), (15.6, 7.7))
ax.text(80, 3.2, "nạp adapter mới, sang bài toán tiếp theo", fontsize=14.5, color=NAVY, ha="center", va="center",
        bbox=dict(fc="white", ec="none", pad=5))
for e in ("png", "svg"): fig.savefig(f"iteration1_v2.{e}", dpi=200, facecolor="white")
