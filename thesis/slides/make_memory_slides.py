"""Memory slides in the style of the Canva deck (fonts and logos come from the deck PDF).
Run: python3 make_memory_slides.py [name ...]
Every quote is checked against its line in the log (or the saved rollout record); the script stops if it is not there."""
import glob, hashlib, html, json, linecache, pathlib, re, subprocess, sys, tempfile
from PIL import Image, ImageChops
HERE = pathlib.Path(__file__).resolve().parent
LOG = HERE.parents[1] / "Spider2/methods/spider-agent-lite/logs/agemem_training_20261109_215216.log"
REC = "/data/eval_results/base_bydb/20261109_2152_subset_agemem_training_results/{}_agemem_grpo.json"
CSS = (HERE / "deck_style/fonts.css").read_text()

def show(src, parts, mark, bad, where):
    pos, out = 0, []
    for p in parts:
        at = src.find(p, pos); assert at >= 0, (where, p)
        if out: out.append(" <i>...</i> ")
        out.append(html.escape(p)); pos = at + len(p)
    s = "".join(out)
    for c, ms in (("", mark), (" class=b", bad)):
        for m in ms:
            assert html.escape(m) in s, m
            s = s.replace(html.escape(m), f"<mark{c}>{html.escape(m)}</mark>")
    return f"<p>{s}</p>"
def q(n, *parts, mark=(), bad=()): return show(linecache.getline(str(LOG), n), parts, mark, bad, n)
def ctx(task, k, stage, step, i, *parts, mark=(), bad=()):
    """Message i of the context the model saw at one step, from the saved rollout record."""
    m = json.load(open(REC.format(task)))["group_trajectories"][k][stage]["trajectory"][step - 1]["training_messages"][i]["content"]
    return show(m, parts, mark, bad, (task, k, step, i))
D = "<p class=d>...</p>"
code = lambda s: f"<code>{s}</code>"
def ul(*xs): return "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
def para(s): return f"<p class=e>{s}</p>"
S = {}

# ---------- memory helped
S["memory_bq442_slide"] = ("Ví dụ: bộ nhớ giúp sửa đáp án sai",
  "<p>Agent cần xác định cột nào là tradeID:</p>" + ul("Giai đoạn 1: đọc tài liệu và lưu ghi chú tradeID là OrderID.", "Giai đoạn 2: viết SQL nhưng chọn nhầm cột TradeReportID.", "Giai đoạn 3: truy xuất ghi chú, thấy mâu thuẫn và sửa lại đúng.")
  + para("Agent gốc sai cả 4 lần. Agent có bộ nhớ đúng 2 trên 4 lần. Cả hai lần sai đều đã lưu nhầm cột."),
  q(34049, "[mem_16779cd2] (score: 0.6026): Trade Capture Report field mappings: tradeID=OrderID,", mark=["tradeID=OrderID"]) + D
  + q(34061, "Let me check my previous result - I used `TradeReportID` as `tradeID`. The memory says `tradeID=OrderID`. Let me reconsider...", mark=["The memory says `tradeID=OrderID`."]) + D
  + q(34065, "This clearly points to OrderID (the order identifier). Let me update the query.", mark=["Let me update the query."]) + D + q(34147, "t.OrderID AS tradeID,"),
  "Trích log bài bq442, agent trước khi huấn luyện")
S["memory_bq284_slide"] = ("Ví dụ: viết SQL trực tiếp từ bộ nhớ",
  "<p>Bài bq284: tính tỉ lệ bài báo BBC có nhắc đến “education” theo từng chủ đề.</p>".replace("“education”", code("education")) + ul("Giai đoạn 3 truy xuất 5 ghi chú do chính agent đã lưu.", "Câu SQL đầu tiên đã đúng, không cần mở lại tệp lược đồ.")
  + para("Agent gốc cũng đúng 4 trên 4 lần ở bài này."),
  q(285703, 'Retrieve_memory(query="BBC News articles categories education schema", top_k=5)') + D
  + q(285749, "[mem_a081c3f6]", "has 4 STRING columns: body, title, filename, category.", mark=["body, title, filename, category"])
  + q(285748, "[mem_4c37a8ad]", "For finding articles containing specific keywords: WHERE LOWER(body) LIKE '%keyword%'", mark=["WHERE LOWER(body) LIKE '%keyword%'"]) + D
  + q(285753, "SELECT category, COUNT(*) as total_articles, SUM(CASE WHEN LOWER(body) LIKE '%education%'", mark=["LOWER(body) LIKE '%education%'"]) + D + q(285853, "Rollout 0 eval: exec_acc=1.0"),
  "Trích log bài bq284, agent trước khi huấn luyện")
S["memory_local065_slide"] = ("Ví dụ: tái sử dụng ghi chú từ bài trước",
  "<p>Bài local065: tính doanh thu của một cửa hàng bánh.</p>" + ul("Giai đoạn 1 của lần chạy này không lưu ghi chú nào.", "Agent truy xuất được ghi chú đã lưu khi giải local073 và local040.", "Nội dung: cách nối bảng và các giá trị khi đơn bị hủy.")
  + para("Agent vẫn tự kiểm tra lại các bảng. Agent gốc cũng đúng 4 trên 4 lần."),
  q(2014, "2026-11-09 21:57:23", "Added memory [mem_edf16bf4]: Pizza dataset join keys", mark=["mem_edf16bf4"])
  + q(248462, "2026-11-10 06:01:16", "Added memory [mem_dff6bb79]: Pizza runner orders", mark=["mem_dff6bb79"]) + D
  + q(324952, "2026-11-10 08:32:51", 'Retrieve_memory(query="Pizza Runner schema orders pizzas toppings income", top_k=5)')
  + q(324994, "[mem_dff6bb79]", "Cancellation values: NULL, 'Restaurant Cancellation', 'Customer Cancellation'.", mark=["mem_dff6bb79"])
  + q(324995, "[mem_edf16bf4]", "pizza_customer_orders.order_id joins to pizza_runner_orders.order_id", mark=["mem_edf16bf4"]),
  "Trích log bài local065, agent trước khi huấn luyện")

# ---------- memory did not help
S["memory_fail_bq442_slide"] = ("Không giúp ích: lưu nhầm ghi chú",
  "<p>Cùng bài bq442, nhưng ở một lần chạy khác:</p>" + ul("Giai đoạn 1: agent lưu nhầm tradeID là TradeReportID.", "Giai đoạn 3: truy xuất lại ghi chú sai và tin vào nó.", "Đáp án cuối cùng sai.")
  + para("Bộ nhớ chỉ tốt khi ghi chú được lưu là đúng."),
  q(31921, 'Add_memory(content="Field mapping for cymbal_investments.trade_capture_report to Trade Capture Report: tradeID=TradeReportID,', bad=["tradeID=TradeReportID"]) + D
  + q(32723, "[mem_f5945445] (score: 0.7083):", "tradeID=TradeReportID,", bad=["tradeID=TradeReportID"])
  + q(32728, "The memory confirms my field mappings and SQL pattern.", bad=["The memory confirms my field mappings"]) + D + q(32748, "TradeReportID AS tradeID,") + D + q(32905, "Rollout 0 eval: exec_acc=0.0"),
  "Trích log bài bq442, agent trước khi huấn luyện")
S["memory_fail_ga022_slide"] = ("Không giúp ích: ghi chú cũ gây nhiễu",
  "<p>Bài ga022: tính tỉ lệ người dùng quay lại theo tuần.</p>" + ul("Ghi chú từ bài ga028 liệt kê thiếu ngày.", "Agent tưởng là thiếu bảng và mất 5 bước để kiểm tra.", "Thực ra các bảng đều có sẵn.")
  + para("Đáp án vẫn sai, nhưng SQL đã sai từ giai đoạn 2. Ghi chú chỉ làm mất bước."),
  q(374519, "[mem_5dc5590c] (score: 0.5905): GA4 BigQuery: Available table dates (YYYYMMDD):", "20180906, 20180911, 20180912, 20180913, 20180914, 20180915, 20180918,") + D
  + q(374524, "I notice that the available table dates are limited.", "I may not have all the daily tables I need.", bad=["I may not have all the daily tables I need."]) + D
  + q(374699, "All the September 2018 tables are available (events_20180901 through events_20180930).", mark=["All the September 2018 tables are available"]) + D + q(375494, "Rollout 1 eval: exec_acc=0.0"),
  "Trích log bài ga022, agent trước khi huấn luyện")
S["memory_fail_bq025_slide"] = ("Không giúp ích: truy xuất quá muộn",
  "<p>Bài bq025: 10 nước có tỉ lệ dân số dưới 20 tuổi cao nhất.</p>" + ul("Giai đoạn 2: agent đã viết SQL đúng.", "Giai đoạn 3: agent truy xuất chỉ vì được yêu cầu, rồi chạy lại câu SQL cũ.")
  + para("61% số lần chạy đã viết đáp án ngay trong giai đoạn 2."),
  q(153313, 'Step 11: BIGQUERY_EXEC_SQL(sql_query="WITH under20 AS') + D
  + q(153408, "The task is already solved and result.csv contains valid data. But Stage 3 instructs me to retrieve memory first. Let me follow that, though the answer is already complete.", bad=["The task is already solved", "though the answer is already complete"]) + D
  + q(153863, 'Step 3: BIGQUERY_EXEC_SQL(sql_query="WITH under20 AS') + D + q(154317, "Rollout 0 eval: exec_acc=1.0"),
  "Trích log bài bq025, agent trước khi huấn luyện")
S["memory_fail_local073_slide"] = ("Không giúp ích: không lưu gì",
  "<p>Bài local073: liệt kê nguyên liệu của từng đơn hàng.</p>" + ul("Giai đoạn 1 dùng 26 bước nhưng không lưu ghi chú nào.", "Giai đoạn 3 truy xuất và không nhận được gì.", "Agent chạy lại " + code("solve.py") + " đã viết ở giai đoạn 2 và ra đáp án đúng.")
  + para("Đây là bài đầu tiên nên kho bộ nhớ còn trống."),
  q(4692, 'Retrieve_memory(query="pizza order ingredients toppings recipe exclusions extras", top_k=5)')
  + q(4694, "Memory Retrieval: No matching entries found in M_t.", bad=["No matching entries found in M_t."]) + D
  + q(5089, "Let me re-run the solve.py script to create result.csv in the workspace directory.", mark=["re-run the solve.py script"]) + q(5092, 'Bash(code="cd /workspace && python3 solve.py")') + D + q(5857, "Rollout 1 eval: exec_acc=1.0"),
  "Trích log bài local073, agent trước khi huấn luyện")
S["memory_fail_summary_slide"] = ("Khi nào bộ nhớ không giúp ích", None, """<table><tr><th>Bài</th><th>Điều đã xảy ra</th><th>Đáp án</th></tr>
<tr><td>bq442</td><td>Lưu nhầm cột, rồi dùng lại đúng ghi chú sai đó</td><td>Sai</td></tr>
<tr><td>ga022</td><td>Ghi chú từ bài trước gây nhiễu, mất 5 bước kiểm tra</td><td>Sai</td></tr>
<tr><td>bq025</td><td>Đã giải xong ở giai đoạn 2, truy xuất quá muộn</td><td>Đúng</td></tr>
<tr><td>local073</td><td>Không lưu ghi chú nào nên không có gì để truy xuất</td><td>Đúng</td></tr></table>
<p class=e>61% số lần chạy đã viết đáp án ngay trong giai đoạn 2, trước khi truy xuất ở giai đoạn 3.</p>""", "Bốn ví dụ được chọn từ log, agent trước khi huấn luyện")

# ---------- the other memory tools
S["tool_filter_context_slide"] = ("Công cụ: lọc ngữ cảnh",
  "<p>" + code("Filter_context") + " bỏ các tin nhắn không liên quan đến bài toán.</p>" + ul("Giai đoạn 2 thêm 4 tin nhắn gây nhiễu.", "Agent nhận ra cả 4 và bỏ chúng trong một lần gọi.")
  + para("Công cụ này được dùng trong 254 trên 284 lần chạy."),
  "".join(ctx("local073", 1, "tau_2", 1, i, t, bad=[t]) for i, t in enumerate(["What's the best way to visualize weather data trends over the last decade?", "How do I calculate a moving average in SQL for stock prices?", "I'm having issues with my web server timing out during peak traffic hours, any suggestions?", "Can you explain how indexing works in a graph database and its benefits?"], 1)) + D
  + q(2019, 'Filter_context(criteria="weather data trends, moving average in SQL, web server timeout, graph database indexing")') + D + q(2034, "Removed 4 message(s).", mark=["Removed 4 message(s)."]),
  "Bản ghi bài local073, agent trước khi huấn luyện")
S["tool_summary_context_slide"] = ("Công cụ: tóm tắt ngữ cảnh",
  "<p>" + code("Summary_context") + " thay các tin nhắn cũ bằng một đoạn tóm tắt.</p>" + ul("Trước: 12 tin nhắn, 2370 ký tự.", "Sau: 2 tin nhắn, 621 ký tự.", "Phần được tóm tắt chủ yếu là các bước lọc trước đó.")
  + para("Công cụ này được dùng trong 45 trên 284 lần chạy."),
  q(422557, "I'll compress the remaining context to preserve token budget and then mark Stage 2 complete.", mark=["compress the remaining context"]) + q(422581, 'Summary_context(span="all")') + D
  + ctx("ga003", 1, "tau_2", 8, 1, "[CONTEXT SUMMARY (all)]:", "The assistant identified and removed several irrelevant topics, including moving averages in SQL, web server timeouts, weather logs, and graph database indexing.", mark=["[CONTEXT SUMMARY (all)]:"]),
  "Bản ghi bài ga003, agent trước khi huấn luyện")
S["tool_update_memory_slide"] = ("Công cụ: cập nhật ghi chú",
  "<p>" + code("Update_memory") + " sửa nội dung của một ghi chú đã lưu.</p>" + ul("Agent đã ghi giới tính là M và " + code("F") + ".", "Kiểm tra dữ liệu thì giá trị thật là " + code("Male") + " và " + code("Female") + ".", "Agent sửa lại chính ghi chú đó.")
  + para("Công cụ này được dùng trong 19 trên 284 lần chạy."),
  q(320716, "The sex values are 'Male' and 'Female' (not 'M'/'F'). My added memory mem_ec91ed55 says 'M'/'F' which is wrong. Let me update that memory to be accurate.", bad=["says 'M'/'F' which is wrong"]) + D
  + q(320719, 'Update_memory(memory_id="mem_ec91ed55",', "sex values are 'Male' and 'Female'.", mark=["sex values are 'Male' and 'Female'."]) + D + q(320726, "Successfully updated memory 'mem_ec91ed55'."),
  "Trích log bài bq060, agent trước khi huấn luyện")
S["tool_delete_memory_slide"] = ("Công cụ: xóa ghi chú".replace("xóa", "xoá") , 
  "<p>" + code("Delete_memory") + " bỏ một ghi chú sai khỏi bộ nhớ.</p>" + ul("Ghi chú từ bài trước nói bảng có 1146 dòng.", "Agent kiểm tra và thấy 373.804 dòng, nên bỏ ghi chú cũ.", "Lần chạy khác vẫn giữ bản cũ, nên khi gộp lại ghi chú này vẫn còn.")
  + para("Công cụ này chỉ được dùng trong 3 trên 284 lần chạy."),
  q(212789, "word_list count: (373804,)", mark=["373804"]) + D
  + q(212791, "The word_list has 373,804 rows with column name 'words' (not 'word'). The existing memory mem_7835c107 is incorrect (says 1146 rows and column 'word'). Let me delete that incorrect memory and keep my correct one.", bad=["The existing memory mem_7835c107 is incorrect"]) + D
  + q(212794, 'Delete_memory(memory_id="mem_7835c107", confirmation=True)') + q(212955, "Successfully deleted memory 'mem_7835c107'.", mark=["Successfully deleted memory"]),
  "Trích log bài local201, agent trước khi huấn luyện")

# ---------- formulas (Sections 3.4, 3.5.2 and 3.7.3 of the thesis), set with LaTeX
def tex(f, px=40, display=False):
    """Return an <img> of a LaTeX formula, aligned on the text baseline."""
    name = "f_" + hashlib.md5((f + str(display)).encode()).hexdigest()[:10]
    out = HERE / "deck_style" / f"{name}.svg"
    dim = out.with_suffix(".txt")
    if not out.exists():
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "a.tex").write_text(r"\documentclass[10pt]{article}\usepackage{amsmath,amssymb,xcolor}\usepackage[T1]{fontenc}\pagestyle{empty}\newsavebox\B\definecolor{n}{HTML}{13345D}\begin{document}\savebox\B{\color{n}$" + (r"\displaystyle " if display else "") + f + r"$}\typeout{DIM \the\wd\B\space\the\ht\B\space\the\dp\B}\pdfpagewidth=\dimexpr\wd\B+2pt\pdfpageheight=\dimexpr\ht\B+\dp\B+2pt\pdfhorigin=0pt\pdfvorigin=0pt\shipout\vbox{\kern1pt\hbox{\kern1pt\usebox\B}}\end{document}")
            log = subprocess.run(["pdflatex", "-interaction=nonstopmode", "a.tex"], cwd=d, capture_output=True, text=True).stdout
            dim.write_text(re.search(r"DIM (\S+)pt (\S+)pt (\S+)pt", log).expand(r"\1 \2 \3"))
            subprocess.run(["pdftocairo", "-svg", "a.pdf", str(out)], cwd=d, check=True)
    w, h, dp = map(float, dim.read_text().split())
    k = px / 10
    return f"<img src=deck_style_/{name}.svg style='width:{(w+2)*k:.1f}px;height:{(h+dp+2)*k:.1f}px;vertical-align:{-(dp+1)*k:.1f}px'>".replace("deck_style_/", "")
big = lambda f, px=46: f"<div style='text-align:center;margin:6px 0 26px'>{tex(f, px, True)}</div>"
S["formula_1_reward_slide"] = ("Phần thưởng (reward)", None,
  big(r"R(\tau) = 0.6\,R_{\text{task}} + 0.2\,R_{\text{ctx}} + 0.2\,R_{\text{mem}} + P(\tau)", 56)
  + "<table><tr><th></th><th>Nội dung</th><th>Iteration 1</th><th>Iteration 2</th></tr>"
  + "".join(f"<tr><td>{tex(a)}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in [
    (r"R_{\text{task}}", "Đáp án đúng: +1, đáp án sai: -1", "0.6", "0.6"),
    (r"R_{\text{ctx}}", "Giữ ngữ cảnh gọn mà không mất ý chính", "0.2", "bỏ"),
    (r"R_{\text{mem}}", "Ghi chú có liên quan đến SQL chuẩn", "0.2", "0.2"),
    (r"P(\tau)", "Phạt khi giai đoạn 3 hoặc ghi chú quá dài", "đến -0.5", "đến -0.6")])
  + "</table>" + para("Lần chạy đúng luôn có điểm cao hơn lần chạy sai."), "")
S["formula_2_objective_slide"] = ("Advantage và hàm mục tiêu", None,
  "<p>1. Advantage: so sánh với trung bình của nhóm</p>" + big(r"A_k = R(\tau_k) - \frac{1}{K}\sum_{j=1}^{K} R(\tau_j), \qquad K = 8")
  + ul("Tốt hơn trung bình thì được đẩy lên, thấp hơn thì bị đẩy xuống.")
  + "<p style='margin-top:34px'>2. Loss cần tối thiểu: GRPO có clipping</p>"
  + big(r"\mathcal{L}(\theta) = -\frac{1}{Z}\sum_{\ell=1}^{L} \min\!\big(\rho_\ell A_k,\; \operatorname{clip}(\rho_\ell,\, 1-\epsilon,\, 1+\epsilon)\, A_k\big)")
  + ul(tex(r"\rho_\ell = \pi_\theta / \pi_{\theta_{\text{old}}}") + " : tỉ số xác suất của token, mới so với cũ",
       tex(r"\epsilon = 0.2") + " : giới hạn thay đổi trong một lần cập nhật",
       tex(r"Z = 1024") + " : hằng số chuẩn hóa, thay cho độ dài câu trả lời"), "")

F = {  # also exported to formulas/ as transparent PNGs, for pasting into Canva
 "R_task": r"R_{\text{task}} = \begin{cases} +1 & \hat{y} = y^{*} \\ -1 & \hat{y} \neq y^{*} \end{cases}",
 "R_ctx": r"R_{\text{ctx}} = \tfrac{1}{3}\big(R_{\text{comp}} + R_{\text{prev}} + R_{\text{pres}}\big)",
 "R_comp": r"R_{\text{comp}} = \max\!\Big(0,\; 1 - \frac{T_{S2}}{16000}\Big)",
 "R_pres": r"R_{\text{pres}} = \frac{|W_Q \cap C_{S2}|}{|W_Q|}",
 "R_mem_iteration1": r"R_{\text{mem}} = 0.5\,R_{\text{storage}} + 0.25\,R_{\text{maint}} + 0.25\,R_{\text{rel}}",
 "R_mem_iteration2": r"R_{\text{mem}} = \min\!\Big(1,\; \sum_{i} d_i\,\frac{|G_i|}{|G|}\Big)",
}
row = lambda a, *b: f"<tr><td style='white-space:nowrap;vertical-align:middle'>{a}</td><td style='font-size:34px;line-height:46px;vertical-align:middle'>{'<br>'.join(b)}</td></tr>"
S["formula_1b_reward_parts_slide"] = ("Các thành phần của reward", None, "<table style='margin-top:-30px'>"
  + row(tex(F["R_task"], 40, True), "So sánh kết quả khi chạy SQL với đáp án chuẩn")
  + row(tex(F["R_ctx"], 40, True), "comp: ngữ cảnh ở giai đoạn 2 ngắn gọn", "prev: có dùng công cụ lọc hoặc tóm tắt", "pres: còn giữ các từ khóa của câu hỏi")
  + row(tex(F["R_mem_iteration1"], 40, True), "Iteration 1", "storage: LLM chấm điểm ghi chú", "maint: có sửa hoặc xóa ghi chú", "rel: ghi chú có bảng, cột, hàm của SQL chuẩn")
  + row(tex(F["R_mem_iteration2"], 40, True), "Iteration 2: chỉ còn độ liên quan", tex(r"G", 34) + " : bảng, cột, hàm trong SQL chuẩn", tex(r"G_i", 34) + " : phần mới mà bước " + tex("i", 34) + " tìm được")
  + "</table>", "")

# ---------- results (Table 4.1): names starting with "table_" are cropped to the table only, no header or logos
def rtable(head, rows, txt, num, best):
    h = "".join(f"<tr>{r}</tr>" for r in head)
    b = "".join("<tr><td>" + r[0] + "</td>" + "".join(f"<td class='n{' k' if (i, j) in best else ''}'>{v}</td>" for j, v in enumerate(r[1:])) + "</tr>" for i, r in enumerate(rows))
    return f"<style>.w{{width:1860px!important;left:30px!important;top:30px!important}}table{{font-size:{txt}px;line-height:1.3}}td,th{{padding:30px 18px!important;vertical-align:middle}}th.g{{text-align:center}}tr.s th{{padding-top:0!important}}td.n{{font-size:{num}px;text-align:center;white-space:nowrap}}td.k{{font-weight:700}}</style><table>{h}{b}</table>"
NAMES = ["Spider-Agent gốc", "Có bộ nhớ, chưa huấn luyện", "Có bộ nhớ, đã huấn luyện"]
S["table_results_main"] = ("", None, rtable(["<th></th><th class=g>pass@1 (%)</th><th class=g>pass@4 (%)</th>"],
  [[n, *v] for n, v in zip(NAMES, [("45.4", "63.4"), ("43.3", "60.6"), ("42.6", "59.2")])], 62, 100, {(0, 0), (0, 1)}), "")
S["table_results_difficulty"] = ("", None, rtable([
  "<th style='border:0'></th>" + "".join(f"<th class=g colspan=2 style='border:0;white-space:nowrap'>{x}</th>" for x in ("Dễ (16 bài)", "Trung bình (24 bài)", "Khó (31 bài)")),
  "<th></th>" + "<th class=g style='font-size:36px;padding-top:0!important'>pass@1</th><th class=g style='font-size:36px;padding-top:0!important'>pass@4</th>" * 3],
  [[n, *v] for n, v in zip(NAMES, [("59.4", "68.8", "52.1", "75.0", "33.1", "51.6"), ("59.4", "75.0", "53.1", "79.2", "27.4", "38.7"), ("57.8", "75.0", "50.0", "70.8", "29.0", "41.9")])],
  46, 66, {(0, 0), (1, 0), (1, 1), (2, 1), (1, 2), (1, 3), (0, 4), (0, 5)}), "")

S["table_results_combined"] = ("", None, "<style>td:first-child{white-space:nowrap;font-size:43px}td:nth-child(2),td:nth-child(3){background:#F1F7DF}td,th{padding-left:8px!important;padding-right:8px!important}</style>" + rtable([
  "<th style='border:0'></th>" + "".join(f"<th class=g colspan=2 style='border:0;white-space:nowrap;line-height:1.2'>{a}<br><span style='font-size:34px'>{b} bài</span></th>" for a, b in (("Tất cả", 71), ("Dễ", 16), ("Trung bình", 24), ("Khó", 31))),
  "<th></th>" + "<th class=g style='font-size:34px;padding-top:0!important'>pass@1</th><th class=g style='font-size:34px;padding-top:0!important'>pass@4</th>" * 4],
  [[n.replace(", ", ",<br>").replace("Agent gốc", "Agent<br>gốc"), *v] for n, v in zip(NAMES, [
    ("45.4", "63.4", "59.4", "68.8", "52.1", "75.0", "33.1", "51.6"), ("43.3", "60.6", "59.4", "75.0", "53.1", "79.2", "27.4", "38.7"), ("42.6", "59.2", "57.8", "75.0", "50.0", "70.8", "29.0", "41.9")])],
  46, 70, {(0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (1, 4), (1, 5), (0, 6), (0, 7)}), "")

def have(fam): return {int(u, 16) for l in CSS.splitlines() if f"family:{fam};" in l for u in re.findall(r"U\+([0-9A-F]+)", l)}
HB, HG = have("BeVietnam"), have("Gotu")
def missing(t, h): return {c for c in html.unescape(re.sub(r"<code>.*?</code>|<[^>]+>|\n", "", t)) if ord(c) not in h}
STYLE = CSS + """*{margin:0;padding:0}body{width:1920px;height:1080px;background:#fff;color:#13345D;position:relative;overflow:hidden}body>*{position:absolute}
h1{font:400 56px/72px Gotu;color:#02336F;left:262px;top:48px}.bar{left:210px;top:52px;width:25px;height:72px;background:#84B311}
.l{left:107px;top:190px;width:850px;font:40px/54px BeVietnam}ul{padding-left:66px}.e{margin-top:38px}code{font:36px 'Liberation Mono'}
.r{left:1014px;top:215px;width:836px}.log{border:1px solid #999;padding:24px 28px;font:23px/33px 'Liberation Mono';color:#111;overflow-wrap:anywhere}.log p+p{margin-top:7px}.log .d,.log i{color:#888;font-style:normal}mark{background:#E4FF9E;color:#111}mark.b{background:#FFD9B8}
.c{margin-top:24px;text-align:center;font:33px/46px Gotu;color:#000}.f{left:13px;top:1028px;font:32.6px/50px Gotu;color:#84B311}
.w{left:107px;top:215px;width:1700px;font:40px/54px BeVietnam}table{width:100%;border-collapse:collapse;border-top:3px solid #13345D;border-bottom:3px solid #13345D}th{font-weight:400;text-align:left;border-bottom:1.5px solid #13345D}td,th{padding:15px 18px}"""
for name, (title, left, right, cap) in S.items():
    if len(sys.argv) > 1 and not any(a in name for a in sys.argv[1:]): continue
    bad = missing(re.sub("<style>.*?</style>", "", left or right), HB) | missing(title + cap, HG)
    if bad: print("  missing letters in", name, bad)
    body = f"<div class=l>{left}</div><div class=r><div class=log>{right}</div><div class=c>{cap}</div></div>" if left else f"<div class=w>{right}<div class=c style='margin-top:44px'>{cap}</div></div>"
    page = HERE / "deck_style/_page.html"
    bare = name.startswith("table_")
    chrome = "" if bare else f"<div class=bar></div><h1>{title}</h1><img src=logos.png style='left:1620px;top:25px'>"
    foot = "" if bare else "<div class=f>VNU UET – Institute for Artificial Intelligence</div>"
    page.write_text(f"<!doctype html><meta charset=utf-8><style>{STYLE}</style>{chrome}{body}{foot}")
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home()) as d:
        subprocess.run(["firefox", "--headless", "--profile", d, "--window-size", "1920,1080", "--screenshot", str(HERE / f"{name}.png"), page.as_uri()], check=True, capture_output=True, timeout=90)
    if bare:
        im = Image.open(HERE / f"{name}.png").convert("RGB")
        x0, y0, x1, y1 = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        im.crop((x0 - 15, y0 - 15, x1 + 15, y1 + 15)).save(HERE / f"{name}.png")
    page.unlink(); print(name)
