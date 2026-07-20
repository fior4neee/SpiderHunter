# ================================
# Standard library imports
# ================================
import ast
import base64
import json
import re
import urllib
import urllib.parse
from typing import Any

# ================================
# Third-party imports
# ================================
import duckdb
import pandas as pd
from IPython.display import display, HTML

# ================================
# Personal / local imports
# ================================


def print_html(content: Any, title: str | None = None, is_image: bool = False):
    """
    Pretty-print inside a styled card.
    - If is_image=True and content is a string: treat as image path/URL and render <img>.
    - If content is a pandas DataFrame/Series: render as an HTML table.
    - Otherwise (strings/otros): show as code/text in <pre><code>.
    """
    try:
        from html import escape as _escape
    except ImportError:
        _escape = lambda x: x

    def image_to_base64(image_path: str) -> str:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    # Render content
    if is_image and isinstance(content, str):
        b64 = image_to_base64(content)
        rendered = f'<img src="data:image/png;base64,{b64}" alt="Image" style="max-width:100%; height:auto; border-radius:8px;">'
    elif isinstance(content, pd.DataFrame):
        rendered = content.to_html(classes="pretty-table", index=False, border=0, escape=False)
    elif isinstance(content, pd.Series):
        rendered = content.to_frame().to_html(classes="pretty-table", border=0, escape=False)
    elif isinstance(content, str):
        rendered = f"<pre><code>{_escape(content)}</code></pre>"
    else:
        rendered = f"<pre><code>{_escape(str(content))}</code></pre>"

    css = """
    <style>
    .pretty-card{
      font-family: ui-sans-serif, system-ui;
      border: 2px solid transparent;
      border-radius: 14px;
      padding: 14px 16px;
      margin: 10px 0;
      background: linear-gradient(#fff, #fff) padding-box,
                  linear-gradient(135deg, #3b82f6, #9333ea) border-box;
      color: #111;
      box-shadow: 0 4px 12px rgba(0,0,0,.08);
    }
    .pretty-title{
      font-weight:700;
      margin-bottom:8px;
      font-size:14px;
      color:#111;
    }
    /* 🔒 Solo afecta lo DENTRO de la tarjeta */
    .pretty-card pre, 
    .pretty-card code {
      background: #f3f4f6;
      color: #111;
      padding: 8px;
      border-radius: 8px;
      display: block;
      overflow-x: auto;
      font-size: 13px;
      white-space: pre-wrap;
    }
    .pretty-card img { max-width: 100%; height: auto; border-radius: 8px; }
    .pretty-card table.pretty-table {
      border-collapse: collapse;
      width: 100%;
      font-size: 13px;
      color: #111;
    }
    .pretty-card table.pretty-table th, 
    .pretty-card table.pretty-table td {
      border: 1px solid #e5e7eb;
      padding: 6px 8px;
      text-align: left;
    }
    .pretty-card table.pretty-table th { background: #f9fafb; font-weight: 600; }
    </style>
    """

    title_html = f'<div class="pretty-title">{title}</div>' if title else ""
    card = f'<div class="pretty-card">{title_html}{rendered}</div>'
    display(HTML(css + card))


def clean_json_block(raw: str) -> str:
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    return raw.strip()


# --- utils.py (añade estas funciones) ---


_URL_RE = re.compile(r"https?://[^\s\)\]\}<>\"']+", re.IGNORECASE)

def _extract_hostname(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).hostname or ""
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""

def extract_urls(text: str) -> list[dict[str, Any]]:
    """
    Best-effort URL extractor from arbitrary text.
    Returns list of {title, url, source} dicts (title/source may be None).
    """
    if not isinstance(text, str):
        text = str(text)
    urls = _URL_RE.findall(text)
    items = []
    for u in urls:
        host = _extract_hostname(u)
        items.append({"title": None, "url": u, "source": host or None})
    return items

def evaluate_anytext_against_domains(TOP_DOMAINS: set[str], payload: Any, min_ratio: float = 0.4):
    """
    Accepts:
      - raw list[dict] (Tavily-like), or
      - raw string (free text with links), or
      - dict with 'results' list
    Returns (ok, report_dict), same shape as before.
    """
    # Normalize into items: list[dict(title,url,source)]
    items = []
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        items = payload["results"]
    elif isinstance(payload, str):
        # try JSON first
        s = payload.strip()
        if s.startswith("```"):
            s = re.sub(r"^```(?:json|text|markdown)?\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        try:
            maybe = json.loads(s)
            if isinstance(maybe, list):
                items = maybe
            else:
                items = extract_urls(payload)
        except Exception:
            items = extract_urls(payload)
    else:
        items = extract_urls(str(payload))

    total = len(items)
    if total == 0:
        return False, {"total": 0, "approved": 0, "ratio": 0.0, "details": [], "note": "No items/links parsed"}

    details = []
    approved = 0
    for it in items:
        url = (it or {}).get("url")
        host = _extract_hostname(url or "")
        ok = any(host.endswith(dom) for dom in TOP_DOMAINS) if host else False
        if ok:
            approved += 1
        details.append({
            "title": (it or {}).get("title"),
            "url": url,
            "host": host,
            "approved": ok,
        })

    ratio = approved / max(total, 1)
    ok = ratio >= min_ratio
    return ok, {"total": total, "approved": approved, "ratio": ratio, "details": details, "min_ratio": min_ratio}

def evaluate_references(history: list[tuple[str, str, str]], TOP_DOMAINS: set[str], min_ratio: float = 0.4) -> str:
    """
    Pure evaluator. Finds the most recent research_agent output (any text or JSON),
    extracts links, compares domains to TOP_DOMAINS, and returns a Markdown PASS/FAIL.
    """
    # 1) Prefer latest research_agent output
    payload = None
    for step, agent, output in reversed(history):
        if agent == "research_agent":
            payload = output
            break
    # 2) Fallback: any output with links or array-looking text
    if payload is None:
        for _, _, output in reversed(history):
            if isinstance(output, str) and (("http://" in output) or ("https://" in output) or ("[" in output and "]" in output)):
                payload = output
                break

    if payload is None:
        ok, report = False, {"total": 0, "approved": 0, "ratio": 0.0, "details": [], "min_ratio": min_ratio}
    else:
        ok, report = evaluate_anytext_against_domains(TOP_DOMAINS, payload, min_ratio=min_ratio)

    status = "✅ PASS" if ok else "⚠️ FAIL"
    header = f"### Evaluation — Tavily Top Domains ({status})"
    summary = (f"- Total: {report['total']}\n"
               f"- Approved: {report['approved']}\n"
               f"- Ratio: {report['ratio']:.0%} (min {int(min_ratio*100)}%)\n")

    rows = (report.get("details") or [])[:10]
    lines = ["| Host | Approved | Title |", "|---|:---:|---|"]
    for r in rows:
        lines.append(f"| {r.get('host') or '-'} | {'✔' if r.get('approved') else '—'} | {r.get('title') or r.get('url') or '-'} |")

    note = "*Note: Evaluation compares extracted link domains to a fixed allow-list (`TOP_DOMAINS`) and does not re-query tools.*"
    return "\n".join([header, summary, *lines, note])


def evaluate_tavily_results(TOP_DOMAINS, raw, min_ratio=0.4):
    """
    Evaluate whether Tavily search results mostly come from trusted domains.

    Args:
        TOP_DOMAINS (set[str]): Set of trusted domains (e.g., 'arxiv.org', 'nature.com').
        raw (str | list[dict]): Tavily output (can be a JSON string or list of dicts with 'url').
        min_ratio (float): Minimum trusted ratio required to pass (e.g., 0.4 = 40%).

    Returns:
        tuple[bool, str]: (flag, markdown_report)
            flag -> True if PASS, False if FAIL
            markdown_report -> Markdown-formatted summary of the evaluation
    """
    import json

    # Normalize input
    results = []
    if isinstance(raw, str):
        try:
            results = json.loads(raw)
        except Exception:
            return False, f"⚠️ Could not parse Tavily output:\n```\n{raw}\n```"
    elif isinstance(raw, list):
        results = raw
    else:
        return False, f"⚠️ Unexpected input type: {type(raw)}"

    # Count trusted vs total
    total = len(results)
    trusted_count = 0
    details = []

    for r in results:
        url = r.get("url", "")
        domain = url.split("/")[2] if "://" in url else url
        trusted = any(td in domain for td in TOP_DOMAINS)
        if trusted:
            trusted_count += 1
        details.append(f"- {url} → {'✅ TRUSTED' if trusted else '❌ NOT TRUSTED'}")

    ratio = trusted_count / total if total > 0 else 0
    flag = ratio >= min_ratio

    # Markdown report
    report = f"""
### Evaluation — Tavily Top Domains
- Total results: {total}
- Trusted results: {trusted_count}
- Ratio: {ratio:.2%}
- Threshold: {min_ratio:.0%}
- Status: {"✅ PASS" if flag else "❌ FAIL"}

**Details:**
{chr(10).join(details)}
"""
    return flag, report


def evaluate_tavily_results(TOP_DOMAINS, raw: str, min_ratio=0.4):
    """
    Evaluate whether plain-text research results mostly come from trusted domains.

    Args:
        TOP_DOMAINS (set[str]): Set of trusted domains (e.g., 'arxiv.org', 'nature.com').
        raw (str): Plain text or Markdown containing URLs.
        min_ratio (float): Minimum trusted ratio required to pass (e.g., 0.4 = 40%).

    Returns:
        tuple[bool, str]: (flag, markdown_report)
            flag -> True if PASS, False if FAIL
            markdown_report -> Markdown-formatted summary of the evaluation
    """
    import re

    # Extract URLs from the text
    url_pattern = re.compile(r'https?://[^\s\]\)>\}]+', flags=re.IGNORECASE)
    urls = url_pattern.findall(raw)

    if not urls:
        return False, """### Evaluation — Tavily Top Domains
No URLs detected in the provided text. 
Please include links in your research results.
"""

    # Count trusted vs total
    total = len(urls)
    trusted_count = 0
    details = []

    for url in urls:
        domain = url.split("/")[2]
        trusted = any(td in domain for td in TOP_DOMAINS)
        if trusted:
            trusted_count += 1
        details.append(f"- {url} → {'✅ TRUSTED' if trusted else '❌ NOT TRUSTED'}")

    ratio = trusted_count / total if total > 0 else 0.0
    flag = ratio >= min_ratio

    # Markdown report
    report = f"""
### Evaluation — Tavily Top Domains
- Total results: {total}
- Trusted results: {trusted_count}
- Ratio: {ratio:.2%}
- Threshold: {min_ratio:.0%}
- Status: {"✅ PASS" if flag else "❌ FAIL"}

**Details:**
{chr(10).join(details)}
"""
    return flag, report


def print_agent_steps(payload: list[dict] | dict):
    """
    Pretty-print agent execution steps inside styled boxes matching Image 2.
    Expects EITHER:
    1. A list of dictionaries with the format:
    {
        "type": "llm_action" | "tool_response" | "final_message" | "tool_sequence",
        "action_name": "search_emails", # optional
        "content": "..." # string or dict
    }
    2. A dictionary representing a Spider2 execution containing a "trajectory" array.
    """
    import json
    import re
    try:
        from html import escape as _escape
    except ImportError:
        _escape = lambda x: x

    # Normalize Spider2 format into our standardized steps format
    steps = []
    if isinstance(payload, dict) and "trajectory" in payload:
        for t in payload["trajectory"]:
            if "observation" in t:
                steps.append({
                    "type": "tool_response",
                    "action_name": "Environment",
                    "content": t["observation"]
                })
            if "response" in t or "action" in t or "thought" in t:
                action_name = "Agent"
                if t.get("action"):
                    match = re.match(r"^([A-Za-z0-9_]+)\(", t["action"])
                    if match:
                        action_name = match.group(1)
                
                content = t.get("response") or f'Thought: {t.get("thought", "")}\nAction: {t.get("action", "")}'
                steps.append({
                    "type": "llm_action",
                    "action_name": action_name,
                    "content": content
                })
        
        if payload.get("finished") and payload.get("result"):
            steps.append({
                "type": "final_message",
                "content": f'Task Finished. Result: {payload["result"]}'
            })
    elif isinstance(payload, list):
        steps = payload
    else:
        print("Invalid input format: Expected a list of steps or a dictionary with a 'trajectory' array.")
        return

    css = """
    <style>
    .agent-step-container {
        font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        display: flex;
        flex-direction: column;
        gap: 16px;
        margin: 20px 0;
    }
    .step-box {
        border-radius: 4px;
        padding: 12px 16px;
        color: #1f2937;
        font-size: 14px;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
    }
    .step-header {
        font-weight: 700;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .step-header span.action-name {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
        font-weight: 400;
        font-size: 13px;
    }
    .step-content {
        margin: 0;
    }
    .step-content pre {
        margin: 0;
        padding: 0;
        background: transparent;
        color: #1f2937;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
        font-size: 13px;
        white-space: pre-wrap;
    }
    
    /* Box Types */
    .step-llm {
        background-color: #f3f4f6; /* light gray */
        border-left: 4px solid #4b5563; /* dark gray */
    }
    .step-tool {
        background-color: #eff6ff; /* light blue */
        border-left: 4px solid #3b82f6; /* blue */
    }
    .step-final {
        background-color: #f0fdf4; /* light green */
        border-left: 4px solid #22c55e; /* green */
    }
    .step-sequence {
        background-color: #fafafa; /* very light gray/white */
        border-left: 4px solid #a8a29e; /* stone */
    }
    </style>
    """

    html_parts = ['<div class="agent-step-container">']
    
    for step in steps:
        stype = step.get("type", "llm_action")
        action = step.get("action_name", "")
        content = step.get("content", "")
        
        # Determine styling
        if stype == "llm_action":
            box_class = "step-llm"
            icon = "🧠"
            title = "LLM Action:"
        elif stype == "tool_response":
            box_class = "step-tool"
            icon = "🔧"
            title = "Tool Response:"
        elif stype == "final_message":
            box_class = "step-final"
            icon = "✅"
            title = "Final Assistant Message:"
        elif stype == "tool_sequence":
            box_class = "step-sequence"
            icon = "🧭"
            title = "Tool Sequence:"
        else:
            box_class = "step-llm"
            icon = "🔹"
            title = "Step:"
            
        action_html = f'<span class="action-name">{_escape(action)}</span>' if action else ""
        header_html = f'<div class="step-header"><span>{icon}</span> {title} {action_html}</div>'
        
        # Format content
        if isinstance(content, dict) or isinstance(content, list):
            content_str = json.dumps(content, indent=2)
            content_html = f'<pre><code>{_escape(content_str)}</code></pre>'
        elif stype in ["llm_action", "tool_response"]:
            # usually code block
            content_html = f'<pre><code>{_escape(str(content))}</code></pre>'
        else:
            # plain text
            content_html = f'<div>{_escape(str(content))}</div>'
            
        box_html = f'''
        <div class="step-box {box_class}">
            {header_html}
            <div class="step-content">{content_html}</div>
        </div>
        '''
        html_parts.append(box_html)
        
    html_parts.append('</div>')
    
    from IPython.display import display, HTML
    display(HTML(css + "\\n" + "\\n".join(html_parts)))
