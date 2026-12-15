"""Memory examples for the slides. Run: python3 make_memory_examples.py
Every log quote is looked up at its line in the evaluation log; the script stops if the text is not there."""
import html, linecache, pathlib, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent
LOG = HERE.parents[1] / "Spider2/methods/spider-agent-lite/logs/agemem_training_20261109_215216.log"

def q(line, *parts, hl=()):
    """Verbatim pieces of one log line, joined by [...]; hl = [(text, css class)]."""
    src = linecache.getline(str(LOG), line).rstrip("\n"); pos = 0; out = []
    for i, p in enumerate(parts):
        at = src.find(p, pos)
        assert at >= 0, (line, p)
        if i or (at > 0 and not src[:at].isspace()): out.append("<i>[…]</i> ")
        out.append(html.escape(p) + " "); pos = at + len(p)
    if src[pos:].strip(): out.append("<i>[…]</i>")
    s = "".join(out)
    for t, c in hl:
        e = html.escape(t); assert e in s, t
        s = s.replace(e, f"<b class={c}>{e}</b>")
    return f"<div class=l><span class=n>{line}</span><span>{s}</span></div>"

CSS = """*{box-sizing:border-box;margin:0}body{width:1600px;height:900px;padding:36px 48px 0;font-family:'Noto Sans','DejaVu Sans';color:#003070;background:#fff;position:relative}
h1{font-size:38px;line-height:1.2}h2{font-size:23px;font-weight:400;color:#5B6B80;margin:6px 0 20px}
.p{border:2px solid #C9D3E0;border-radius:10px;margin-bottom:14px;overflow:hidden}.p>h3{background:#EAF0F8;font-size:22px;padding:8px 16px}.p.g{border-color:#6E9A0E}.p.g>h3{background:#EEF5DC}.p.o{border-color:#C05A00}.p.o>h3{background:#FBEDE0}
.l{display:flex;gap:16px;font:19px/1.42 'DejaVu Sans Mono';color:#1d2733;padding:8px 16px}.n{color:#93a0b0;min-width:84px;text-align:right}i{color:#93a0b0;font-style:normal}
.ok{background:#DDEDB8;color:#3d5800;padding:0 3px}.bad{background:#F8D5B5;color:#8a3d00;padding:0 3px}
.f{position:absolute;left:48px;right:48px;bottom:20px;font-size:16px;color:#5B6B80}
.row{display:flex;gap:34px}.c{flex:1;border:3px solid #003070;border-radius:16px;padding:20px 22px;height:280px;position:relative}.c h3{font-size:25px;margin-bottom:12px}.c p{font-size:22px;line-height:1.4}
.c+.c:before{content:'➜';position:absolute;left:-36px;top:108px;font:34px 'DejaVu Sans'}.c code{display:block;font:bold 21px/1.4 'DejaVu Sans Mono';padding:9px 10px;border-radius:8px;margin:12px 0}
table{width:100%;border-collapse:collapse;margin-top:34px;font-size:25px}td,th{padding:14px 14px;border-bottom:1px solid #C9D3E0;text-align:left}th{color:#5B6B80;font-weight:400}td code{font:bold 21px 'DejaVu Sans Mono'}.G{color:#4f7400}.O{color:#C05A00}.four .c{height:320px}.four .c+.c:before{content:none}.four p{margin-top:14px}.big{font-size:30px;margin-top:60px;line-height:1.4}.big b{font-size:52px;color:#C05A00}"""
FOOT = "Trích nguyên văn từ log đánh giá (số bên trái là số dòng; lần chạy đánh số từ 0; […] là phần lược bỏ). Agent có bộ nhớ, trước khi huấn luyện. Ví dụ được chọn."
def panel(t, body, c=""): return f"<div class='p {c}'><h3>{t}</h3>{body}</div>"
def page(h, sub, body, foot=FOOT): return f"<!doctype html><meta charset=utf-8><style>{CSS}</style><h1>{h}</h1><h2>{sub}</h2>{body}<div class=f>{foot}</div>"

P = {}
P["memory_bq442_figure"] = page("Bộ nhớ giúp agent sửa đáp án sai (bq442)", "Cột nào là <b>tradeID</b>? Tài liệu ghi: “unique identifier for each <b>order</b>”", """
<div class=row>
<div class=c><h3>Giai đoạn 1</h3><p>Đọc tài liệu và lưu ghi chú</p><code class=ok>tradeID=OrderID</code><p>Ghi vào bộ nhớ dài hạn</p></div>
<div class=c style="border-color:#C05A00"><h3 class=O>Giai đoạn 2</h3><p>Viết thử SQL nhưng chọn nhầm cột</p><code class=bad>TradeReportID<br>AS tradeID</code></div>
<div class=c style="border-color:#6E9A0E"><h3 class=G>Giai đoạn 3: truy xuất</h3><p>Ghi chú mâu thuẫn với SQL đã viết</p><code class=ok>tradeID=OrderID</code><p>Agent đọc lại định nghĩa</p></div>
<div class=c style="border-color:#6E9A0E"><h3 class=G>Giai đoạn 3: sửa SQL</h3><p>Đổi sang cột đúng</p><code class=ok>t.OrderID<br>AS tradeID</code><p class=G><b>✔ Đáp án đúng</b></p></div>
</div>
<table><tr><th>Các lần chạy bài này</th><th>Cột dùng trong đáp án</th><th>Kết quả</th></tr>
<tr><td>Agent gốc, cả 4 lần</td><td><code class=O>TradeReportID</code></td><td class=O>0/4 đúng</td></tr>
<tr><td>Agent có bộ nhớ, 2 lần lưu nhầm cột</td><td><code class=O>TradeReportID</code></td><td class=O>0/2 đúng</td></tr>
<tr><td>Agent có bộ nhớ, 2 lần lưu đúng cột (gồm lần ở trên)</td><td><code class=G>OrderID</code></td><td class=G><b>2/2 đúng</b></td></tr></table>""",
"Agent có bộ nhớ, trước khi huấn luyện. Ví dụ được chọn từ log đánh giá; độ chính xác chung không tăng.")

OK, BAD = "ok", "bad"
P["memory_bq442_log"] = page("Cách 1: Bộ nhớ sửa một lựa chọn sai", "bq442, lần chạy 3. Agent gốc: 0/4 đúng",
 panel("Giai đoạn 1: lưu ghi chú", q(32028, "Step 13: Add_memory(content=\"Trade Capture Report field mappings: tradeID=OrderID, tradeTimestamp=MaturityDate", hl=[("tradeID=OrderID", OK)]))
 + panel("Giai đoạn 2: viết SQL với cột sai", q(33945, "Step 13: BIGQUERY_EXEC_SQL(sql_query=\"SELECT") + q(33946, "TradeReportID AS tradeID,", hl=[("TradeReportID AS tradeID", BAD)]), "o")
 + panel("Giai đoạn 3: truy xuất ghi chú và đổi ý", q(34049, "[mem_16779cd2] (score: 0.6026): Trade Capture Report field mappings: tradeID=OrderID,", hl=[("tradeID=OrderID", OK)])
   + q(34061, "I used `TradeReportID` as `tradeID`. The memory says `tradeID=OrderID`. Let me reconsider...", hl=[("I used `TradeReportID`", BAD), ("The memory says `tradeID=OrderID`", OK)])
   + q(34065, "This clearly points to OrderID (the order identifier). Let me update the query."), "g")
 + panel("Đáp án cuối cùng", q(34147, "t.OrderID AS tradeID,", hl=[("t.OrderID AS tradeID", OK)]) + q(34204, "Rollout 3 eval: exec_acc=1.0", hl=[("exec_acc=1.0", OK)]), "g"))

P["memory_bq284_log"] = page("Cách 2: Viết SQL trực tiếp từ bộ nhớ", "bq284, lần chạy 0. Không mở tệp lược đồ nào ở giai đoạn 2 và 3",
 panel("Giai đoạn 3, bước 1: truy xuất", q(285703, "Step 1: Retrieve_memory(query=\"BBC News articles categories education schema\", top_k=5)"))
 + panel("Ghi chú do chính agent lưu ở giai đoạn 1", q(285748, "[mem_4c37a8ad]", "For finding articles containing specific keywords: WHERE LOWER(body) LIKE '%keyword%'", hl=[("WHERE LOWER(body) LIKE '%keyword%'", OK)])
   + q(285749, "[mem_a081c3f6]", "Table `bigquery-public-data.bbc_news.fulltext` has 4 STRING columns: body, title, filename, category.", hl=[("4 STRING columns: body, title, filename, category", OK)]), "g")
 + panel("Giai đoạn 3, bước 2: câu SQL đầu tiên đã đúng", q(285753, "Step 2: BIGQUERY_EXEC_SQL(sql_query=\"SELECT category, COUNT(*) as total_articles, SUM(CASE WHEN LOWER(body) LIKE '%education%'", "FROM bigquery-public-data.bbc_news.fulltext GROUP BY category", hl=[("LOWER(body) LIKE '%education%'", OK), ("bigquery-public-data.bbc_news.fulltext", OK)])
   + q(285853, "Rollout 0 eval: exec_acc=1.0", hl=[("exec_acc=1.0", OK)]), "g"),
 FOOT + " Agent gốc cũng đúng 4/4 ở bài này.")

P["memory_local065_log"] = page("Cách 3: Dùng lại ghi chú từ bài toán trước", "local065 (doanh thu pizza), lần chạy 3. Giai đoạn 1 của lần này không lưu ghi chú nào",
 panel("Ghi chú được lưu khi giải local073 và local040", q(2014, "2026-11-09 21:57:23", "Added memory [mem_edf16bf4]: Pizza dataset join keys:", hl=[("mem_edf16bf4", OK)])
   + q(248462, "2026-11-10 06:01:16", "Added memory [mem_dff6bb79]: Pizza runner orders:", hl=[("mem_dff6bb79", OK)]))
 + panel("Nhiều giờ sau, local065 truy xuất lại", q(324952, "2026-11-10 08:32:51", "Step 1: Retrieve_memory(query=\"Pizza Runner schema orders pizzas toppings income\", top_k=5)")
   + q(324994, "[mem_dff6bb79]", "Cancellation values: NULL, 'Restaurant Cancellation', 'Customer Cancellation'.", hl=[("mem_dff6bb79", OK)])
   + q(324995, "[mem_edf16bf4]", "pizza_customer_orders.order_id joins to pizza_runner_orders.order_id", hl=[("mem_edf16bf4", OK)]), "g")
 + panel("Kết quả", q(326133, "Rollout 3 eval: exec_acc=1.0", hl=[("exec_acc=1.0", OK)]), "g"),
 FOOT + " Agent vẫn tự kiểm tra lại các bảng; agent gốc cũng đúng 4/4.")

# --- cases where memory did not help
FIG4 = [("Lưu nhầm", "bq442", "Agent lưu sai cột <b>tradeID</b>, rồi dùng lại đúng ghi chú sai đó", "✘ Sai", "O"),
        ("Ghi chú cũ gây nhiễu", "ga022", "Ghi chú từ bài trước nói thiếu bảng, nên agent mất 5 bước kiểm tra", "✘ Sai (SQL đã sai từ trước)", "O"),
        ("Truy xuất quá muộn", "bq025", "Bài đã giải xong ở giai đoạn 2, agent vẫn truy xuất vì được yêu cầu", "✔ Đúng, không nhờ bộ nhớ", "G"),
        ("Không lưu gì", "local073", "26 bước khám phá, 0 ghi chú; truy xuất trả về rỗng", "✔ Đúng, không nhờ bộ nhớ", "G")]
P["memory_fail_figure"] = page("Khi nào bộ nhớ không giúp ích?", "Bốn tình huống quan sát được trong log",
 "<div class='row four'>" + "".join(f"<div class=c><h3>{i}. {a}</h3><code style='background:#EAF0F8'>{b}</code><p>{c}</p><p class={k}><b>{r}</b></p></div>" for i, (a, b, c, r, k) in enumerate(FIG4, 1)) + "</div>"
 "<p class=big><b>61%</b> số lần chạy đã viết đáp án ngay trong giai đoạn 2, trước bước truy xuất ở giai đoạn 3</p>",
 "Agent có bộ nhớ, trước khi huấn luyện. Bốn ví dụ được chọn để minh hoạ, không phải tỉ lệ đo được; 61% = 172/284 lần chạy trên tập kiểm tra.")

P["memory_fail_bq442_log"] = page("Không giúp 1: Lưu nhầm thì dùng lại cũng sai", "bq442, lần chạy 0. Cột đúng là OrderID",
 panel("Giai đoạn 1: lưu ghi chú sai", q(31921, "Step 12: Add_memory(content=\"Field mapping for cymbal_investments.trade_capture_report", "tradeID=TradeReportID,", hl=[("tradeID=TradeReportID", BAD)]), "o")
 + panel("Giai đoạn 3: truy xuất và tin vào ghi chú đó", q(32723, "[mem_f5945445] (score: 0.7083):", "tradeID=TradeReportID,", hl=[("tradeID=TradeReportID", BAD)])
   + q(32728, "The memory confirms my field mappings and SQL pattern.", hl=[("The memory confirms my field mappings", BAD)]), "o")
 + panel("Đáp án cuối cùng", q(32748, "TradeReportID AS tradeID,", hl=[("TradeReportID AS tradeID", BAD)]) + q(32905, "Rollout 0 eval: exec_acc=0.0", hl=[("exec_acc=0.0", BAD)]), "o"))

P["memory_fail_ga022_log"] = page("Không giúp 2: Ghi chú từ bài trước gây nhiễu", "ga022, lần chạy 1. Ghi chú do bài ga028 lưu",
 panel("Giai đoạn 3: truy xuất một ghi chú thiếu ngày", q(374519, "[mem_5dc5590c] (score: 0.5905): GA4 BigQuery: Available table dates (YYYYMMDD):", "20180906, 20180911, 20180912, 20180913, 20180914, 20180915, 20180918,", hl=[("20180906, 20180911, 20180912, 20180913, 20180914, 20180915, 20180918", BAD)]), "o")
 + panel("Agent nghi ngờ mình thiếu bảng và đi kiểm tra (5 bước)", q(374524, "I notice that the available table dates are limited.", "I may not have all the daily tables I need.", hl=[("I may not have all the daily tables I need", BAD)]), "o")
 + panel("Thực ra các bảng đều có sẵn", q(374699, "All the September 2018 tables are available (events_20180901 through events_20180930). My previous query was correct.", hl=[("All the September 2018 tables are available", OK)]), "g")
 + panel("Agent chạy lại SQL cũ, kết quả vẫn sai", q(375494, "Rollout 1 eval: exec_acc=0.0", hl=[("exec_acc=0.0", BAD)]), "o"),
 FOOT + " SQL đã sai từ giai đoạn 2; ghi chú làm mất bước chứ không gây ra lỗi.")

P["memory_fail_bq025_log"] = page("Không giúp 3: Truy xuất khi đã giải xong", "bq025, lần chạy 0. Agent gốc cũng đúng 4/4",
 panel("Giai đoạn 2: đã viết SQL hoàn chỉnh", q(153313, "Step 11: BIGQUERY_EXEC_SQL(sql_query=\"WITH under20 AS"))
 + panel("Giai đoạn 3: truy xuất chỉ vì được yêu cầu", q(153408, "The task is already solved and result.csv contains valid data. But Stage 3 instructs me to retrieve memory first. Let me follow that, though the answer is already complete.", hl=[("The task is already solved", BAD), ("the answer is already complete", BAD)])
   + q(153468, "The memory confirms my approach:", "My result.csv is already correct and complete."), "o")
 + panel("Chạy lại SQL cũ để tạo lại tệp kết quả", q(153863, "Step 3: BIGQUERY_EXEC_SQL(sql_query=\"WITH under20 AS") + q(154317, "Rollout 0 eval: exec_acc=1.0", hl=[("exec_acc=1.0", OK)]), "g"))

P["memory_fail_local073_log"] = page("Không giúp 4: Không lưu gì nên không có gì để truy xuất", "local073, lần chạy 1. Giai đoạn 1 dùng 26 bước nhưng không gọi Add_memory lần nào",
 panel("Giai đoạn 3: truy xuất", q(4692, "Step 1: Retrieve_memory(query=\"pizza order ingredients toppings recipe exclusions extras\", top_k=5)")
   + q(4694, "Memory Retrieval: No matching entries found in M_t.", hl=[("No matching entries found in M_t", BAD)]), "o")
 + panel("Agent chạy lại script đã viết ở giai đoạn 2", q(5089, "Let me re-run the solve.py script to create result.csv", hl=[("re-run the solve.py script", OK)])
   + q(5092, "Step 5: Bash(code=\"cd /workspace && python3 solve.py\")") + q(5857, "Rollout 1 eval: exec_acc=1.0", hl=[("exec_acc=1.0", OK)]), "g"),
 FOOT + " Đây là bài đầu tiên của lượt đánh giá nên kho bộ nhớ còn trống.")


for name, doc in P.items():
    if len(sys.argv) > 1 and not any(a in name for a in sys.argv[1:]): continue
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home()) as d:
        f = pathlib.Path(d) / "p.html"; f.write_text(doc)
        subprocess.run(["firefox", "--headless", "--profile", d, "--window-size", "1600,900", "--screenshot", str(HERE / f"{name}.png"), f.as_uri()], check=True, capture_output=True, timeout=90)
    print(name)
