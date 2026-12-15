"""bq442 slide in the style of the Canva deck (fonts and logos taken from the deck PDF). Run: python3 make_bq442_slide.py"""
import html, linecache, pathlib, re, subprocess, tempfile
HERE = pathlib.Path(__file__).resolve().parent
LOG = HERE.parents[1] / "Spider2/methods/spider-agent-lite/logs/agemem_training_20261109_215216.log"
def q(n, s, *mark):
    assert s in linecache.getline(str(LOG), n), (n, s)
    s = html.escape(s)
    for m in mark: s = s.replace(html.escape(m), f"<mark>{html.escape(m)}</mark>")
    return f"<p>{s}</p>"
css = (HERE / "deck_style/fonts.css").read_text()
left = """<p>Agent cần xác định cột nào là tradeID:</p>
<ul><li>Giai đoạn 1: đọc tài liệu và lưu ghi chú tradeID là OrderID.</li>
<li>Giai đoạn 2: viết SQL nhưng chọn nhầm cột TradeReportID.</li>
<li>Giai đoạn 3: truy xuất ghi chú, thấy mâu thuẫn và sửa lại đúng.</li></ul>
<p style="margin-top:38px">Agent gốc sai cả 4 lần. Agent có bộ nhớ đúng 2 trên 4 lần. Cả hai lần sai đều đã lưu nhầm cột.</p>"""
title, cap = "Ví dụ: bộ nhớ giúp sửa đáp án sai", "Trích log bài bq442, agent trước khi huấn luyện"
for fam, txt in (("BeVietnam", left), ("Gotu", title + cap)):
    have = {int(u, 16) for l in css.splitlines() if f"family:{fam};" in l for u in re.findall(r"U\+([0-9A-F]+)", l)}
    miss = {c for c in re.sub(r"<[^>]+>|\n", "", txt) if ord(c) not in have}
    print(fam, "missing glyphs:", miss or "none")
log = (q(34049, "[mem_16779cd2] (score: 0.6026): Trade Capture Report field mappings: tradeID=OrderID,", "tradeID=OrderID") + "<p class=d>...</p>"
  + q(34061, "Let me check my previous result - I used `TradeReportID` as `tradeID`. The memory says `tradeID=OrderID`. Let me reconsider...", "The memory says `tradeID=OrderID`.") + "<p class=d>...</p>"
  + q(34065, "This clearly points to OrderID (the order identifier). Let me update the query.", "Let me update the query.") + "<p class=d>...</p>"
  + q(34147, "t.OrderID AS tradeID,"))
doc = f"""<!doctype html><meta charset=utf-8><style>{css}
*{{margin:0;padding:0}}body{{width:1920px;height:1080px;background:#fff;color:#13345D;position:relative;overflow:hidden}}body>*{{position:absolute}}
h1{{font:400 56px/72px Gotu;color:#02336F;left:262px;top:48px}}.bar{{left:210px;top:52px;width:25px;height:72px;background:#84B311}}
.l{{left:107px;top:190px;width:850px;font:40px/54px BeVietnam}}ul{{padding-left:66px}}
.r{{left:1014px;top:215px;width:836px;box-sizing:border-box;border:1px solid #999;padding:26px 28px;font:23px/35px 'Liberation Mono';color:#111}}.r .d{{color:#888}}mark{{background:#E4FF9E;color:#111}}
.c{{left:1014px;width:836px;text-align:center;font:33px/46px Gotu;color:#000;top:CAPpx}}
.f{{left:13px;top:1028px;font:32.6px/50px Gotu;color:#84B311}}</style>
<div class=bar></div><h1>{title}</h1><img src=logos.png style="left:1620px;top:25px"><div class=l>{left}</div><div class=r>{log}</div><div class=c>{cap}</div><div class=f>VNU UET – Institute for Artificial Intelligence</div>""".replace("CAP", "684")
page = HERE / "deck_style/_page.html"; page.write_text(doc)
with tempfile.TemporaryDirectory(dir=pathlib.Path.home()) as d:
    subprocess.run(["firefox", "--headless", "--profile", d, "--window-size", "1920,1080", "--screenshot", str(HERE / "memory_bq442_slide.png"), page.as_uri()], check=True, capture_output=True, timeout=90)
page.unlink()
