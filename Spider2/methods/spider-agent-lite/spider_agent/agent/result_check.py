"""Rule-based checks of result.csv, run when the agent terminates.

Each problem is a short sentence the agent can act on. The checks never look at the
gold answer.
"""
import hashlib
import re
from typing import Any, Dict, List, Optional

import pandas as pd

_TOP_N_RE = re.compile(r"\btop[\s-]*(\d{1,4})\b", re.IGNORECASE)


def file_hash(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def check_result_file(path: str, plan: Optional[Dict[str, Any]] = None, question: str = "") -> List[str]:
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return ["result.csv is empty."]
    except Exception as e:
        return [f"result.csv could not be read as CSV ({e})."]

    problems: List[str] = []
    if len(df) == 0:
        problems.append("result.csv has a header but no rows: the query returned nothing "
                        "(check filter values and joins).")
        return problems

    null_cols = [str(c) for c in df.columns if df[c].isna().all()]
    if null_cols:
        problems.append("These columns are entirely empty: " + ", ".join(null_cols) + ".")

    dup = int(df.duplicated().sum())
    if dup:
        problems.append(f"{dup} row(s) are exact duplicates of another row.")

    planned = (plan or {}).get("output_columns") if isinstance(plan, dict) else None
    if isinstance(planned, list) and planned and len(df.columns) < len(planned):
        problems.append(f"Your plan lists {len(planned)} output columns ({', '.join(map(str, planned))}) "
                        f"but result.csv has {len(df.columns)} ({', '.join(map(str, df.columns))}).")

    m = _TOP_N_RE.search(question or "")
    if m and len(df) > int(m.group(1)):
        problems.append(f"The question asks for the top {m.group(1)} but result.csv has {len(df)} rows.")
    return problems


def format_problems(problems: List[str]) -> str:
    return ("A check of result.csv found:\n" + "\n".join(f"- {p}" for p in problems)
            + "\nFix the query and write result.csv again. If the file is correct as it is, "
              "call Terminate again without changing it.")
