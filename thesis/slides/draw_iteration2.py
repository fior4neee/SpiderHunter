"""Iteration 2 structure (matplotlib). Run: python3 draw_iteration2.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path"})
NAVY, GREEN, ORANGE, GREY = "#003070", "#6E9A0E", "#C05A00", "#5B6B80"
fig = plt.figure(figsize=(16, 8))
ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 160), ylim=(0, 80)); ax.axis("off")

def box(x, y, w, h, fc="white", ec=NAVY, lw=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=lw, ls=ls))
def text(x, y, s, size=16, color=NAVY, weight="normal", ha="left"):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va="center")
def arrow(a, b, color=NAVY, lw=3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=24, lw=lw, color=color, shrinkA=0, shrinkB=0))

# question visible everywhere
box(2, 71, 156, 7, "#EAF0F8")
text(80, 74.5, "Câu hỏi hiển thị trong cả 3 giai đoạn", 17, ORANGE, "bold", "center")

W = 43
stages = [
    (2, "1", "Khám phá", "30 bước", ["Khám phá theo câu hỏi", "Kiểm chứng bằng SQL", "Lưu bảng, khoá nối,\ngiá trị lọc vào bộ nhớ"]),
    (54, "2", "Lập kế hoạch", "5 bước", ["Gọi Submit_plan", "Bảng, khoá nối, bộ lọc,\ncột đầu ra, độ chi tiết", "Chặn lệnh shell và tệp"]),
    (115, "3", "Giải bài toán", "20 bước", ["Nhận câu hỏi + kế hoạch", "Truy xuất bộ nhớ", "Viết SQL, ghi result.csv"]),
]
for x, n, title, steps, items in stages:
    box(x, 39, W, 28)
    ax.scatter(x + 4.5, 62, s=900, color=NAVY, zorder=3)
    text(x + 4.5, 61.9, n, 18, "white", "bold", "center")
    text(x + 8.5, 62, title, 18, weight="bold")
    text(x + W - 2, 62, steps, 13.5, GREY, ha="right")
    y = 55.5
    for s in items:
        k = s.count("\n")
        ax.scatter(x + 4.5, y, s=45, color=NAVY, zorder=3)
        text(x + 7, y - 1.35 * k, s, 15)
        y -= 5 + 2.9 * k

# transitions
arrow((45.6, 52), (53.4, 52)); text(49.5, 57.6, "Giữ", 14.5, NAVY, "bold", "center"); text(49.5, 55, "ngữ cảnh", 11.5, ha="center")
text(106, 62, "Xoá ngữ cảnh", 14, ORANGE, "bold", "center"); text(106, 59, "và tệp đã tạo", 13, ORANGE, ha="center")
arrow((97.6, 52), (114.4, 52)); text(106, 48.4, "kế hoạch", 14.5, NAVY, "bold", "center")

# rule-based checks
for x, w, title, sub in ((54, 43, "Kiểm tra kế hoạch", "bảng, cột có thật; giá trị lọc đã thấy"),
                         (129, 29, "Kiểm tra kết quả", "tệp rỗng, NULL, trùng")):
    box(x, 21, w, 10, "#FFF3E6", ORANGE, 2.2, "--")
    text(x + w / 2, 27.8, title, 15.5, ORANGE, "bold", "center"); text(x + w / 2, 24, sub, 12, ha="center")
for c in (75.5, 143.5):
    arrow((c - 4, 38.6), (c - 4, 31.4), ORANGE); arrow((c + 4, 31.4), (c + 4, 38.6), ORANGE)
    text(c + 5.8, 35, "lỗi → sửa", 13, ORANGE)

# long-term memory
box(2, 5, 156, 9, "#EEF5DC", GREEN, 2.5)
text(80, 9.5, "Bộ nhớ dài hạn", 18, weight="bold", ha="center")
arrow((23.5, 38.6), (23.5, 14.5), GREEN); text(25.5, 26.5, "ghi", 16, GREEN, "bold")
arrow((121, 14.4), (121, 38.5), GREEN); text(119, 26.5, "đọc", 16, GREEN, "bold", "right")
for e in ("png", "svg"): fig.savefig(f"iteration2.{e}", dpi=160, facecolor="white")
