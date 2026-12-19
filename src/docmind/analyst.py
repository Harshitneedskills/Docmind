"""Chat with your data: CSV profiling, natural-language -> pandas, executed in a validated child process."""
import ast
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import llm

MAX_BYTES = 25 * 1024 * 1024
MAX_ROWS = 500_000
RUNNER = Path(__file__).with_name("_runner.py")


class DataError(ValueError):
    pass


# ------------------------------------------------------------------ loading & profiling

def load_csv(data: bytes) -> pd.DataFrame:
    if len(data) > MAX_BYTES:
        raise DataError("file larger than 25 MB")
    df = None
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc, nrows=MAX_ROWS)
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            raise DataError(f"could not parse as CSV ({type(e).__name__})")
    if df is None or df.shape[1] < 2 or len(df) < 5:
        raise DataError("need a table with at least 2 columns and 5 rows")
    df.columns = [re.sub(r"\s+", "_", str(c).strip()) or f"col{i}" for i, c in enumerate(df.columns)]
    for c in df.columns[df.dtypes == object]:  # promote date-looking text columns
        s = df[c].dropna().astype(str).head(60)
        if len(s) and s.str.match(r"^\d{4}-\d{2}-\d{2}|^\d{1,2}/\d{1,2}/\d{2,4}").mean() > 0.9:
            parsed = pd.to_datetime(df[c], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9:
                df[c] = parsed
    return df


def kind_of(s: pd.Series) -> str:
    n = len(s)
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    nun = s.nunique(dropna=True)
    if nun <= 2:
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "id" if nun == n and n > 50 and pd.api.types.is_integer_dtype(s) else "numeric"
    avg = s.dropna().astype(str).str.len().mean() if nun else 0
    if avg > 40:
        return "text"
    return "id" if nun > 0.9 * n and n > 50 else "categorical"


def _f(x):
    return None if x is None or (isinstance(x, float) and (x != x or np.isinf(x))) else float(x)


def profile(df: pd.DataFrame) -> dict:
    n = len(df)
    cols, flags, charts = [], [], []
    for c in df.columns:
        s, k = df[c], kind_of(df[c])
        miss = int(s.isna().sum())
        col = {"name": c, "kind": k, "dtype": str(s.dtype), "missing": miss, "missing_pct": round(100 * miss / n, 1),
               "unique": int(s.nunique(dropna=True))}
        if k == "numeric":
            d = s.dropna()
            if len(d):
                q = d.quantile([.25, .5, .75])
                counts, edges = np.histogram(d, bins=min(20, max(5, int(d.nunique()))))
                col.update(min=_f(d.min()), q1=_f(q[.25]), median=_f(q[.5]), mean=_f(d.mean()), q3=_f(q[.75]),
                           max=_f(d.max()), std=_f(d.std()), skew=_f(d.skew()),
                           hist={"edges": [round(float(e), 4) for e in edges], "counts": [int(x) for x in counts]})
                if abs(col["skew"] or 0) > 2:
                    flags.append({"level": "info", "column": c, "msg": f"heavily skewed (skew {col['skew']:.1f}); consider a log transform"})
        elif k in ("categorical", "boolean"):
            vc = s.value_counts().head(10)
            col["top"] = [{"label": str(i), "n": int(v)} for i, v in vc.items()]
        elif k == "datetime":
            col.update(min=str(s.min().date()), max=str(s.max().date()))
        cols.append(col)
        if miss / n > 0.4:
            flags.append({"level": "warn", "column": c, "msg": f"{col['missing_pct']}% missing"})
        elif miss / n > 0.05:
            flags.append({"level": "info", "column": c, "msg": f"{col['missing_pct']}% missing"})
        if col["unique"] <= 1:
            flags.append({"level": "warn", "column": c, "msg": "constant column (no information)"})
        if k == "id":
            flags.append({"level": "info", "column": c, "msg": "looks like an identifier or free text; excluded from modelling"})
    dups = int(df.duplicated().sum())
    if dups:
        flags.append({"level": "warn", "column": None, "msg": f"{dups} duplicate rows"})

    num = [c["name"] for c in cols if c["kind"] == "numeric" and c["unique"] > 1]
    corr_pairs = []
    if len(num) >= 2:
        cm = df[num].corr(numeric_only=True)
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                v = _f(cm.loc[a, b])
                if v is not None:
                    corr_pairs.append({"a": a, "b": b, "r": round(v, 3)})
        corr_pairs.sort(key=lambda p: -abs(p["r"]))
    for c in cols[:40]:
        if c["kind"] == "numeric" and "hist" in c and len(charts) < 3:
            charts.append({"type": "hist", "title": f"Distribution of {c['name']}", **c["hist"]})
    for c in cols:
        if c["kind"] == "categorical" and c["unique"] <= 12 and len(charts) < 5:
            charts.append({"type": "bar", "title": f"{c['name']} counts", "labels": [t["label"] for t in c["top"]],
                           "values": [t["n"] for t in c["top"]]})
    if corr_pairs:
        a, b = corr_pairs[0]["a"], corr_pairs[0]["b"]
        pts = df[[a, b]].dropna().sample(min(600, len(df)), random_state=0)
        charts.append({"type": "scatter", "title": f"{a} vs {b} (r={corr_pairs[0]['r']})", "xlabel": a, "ylabel": b,
                       "points": [[round(float(x), 4), round(float(y), 4)] for x, y in pts.values]})
    return {"rows": n, "columns": len(df.columns), "memory_kb": int(df.memory_usage(deep=True).sum() / 1024),
            "duplicates": dups, "cols": cols, "flags": flags[:25], "correlations": corr_pairs[:8], "charts": charts,
            "preview": {"columns": list(df.columns), "rows": json.loads(df.head(8).to_json(orient="values", date_format="iso"))},
            "suggestions": suggest_questions(cols)}


def suggest_questions(cols: list[dict]) -> list[str]:
    num = [c["name"] for c in cols if c["kind"] == "numeric" and c["unique"] > 2]
    cat = [c["name"] for c in cols if c["kind"] in ("categorical", "boolean") and 2 <= c["unique"] <= 15]
    dt = [c["name"] for c in cols if c["kind"] == "datetime"]
    out = []
    if num and cat:
        out += [f"average {num[0]} by {cat[0]}", f"top 5 {cat[-1]} by {num[-1]}"]
    if cat:
        out.append(f"count of {cat[0]}")
    if len(num) >= 2:
        out.append(f"correlation between {num[0]} and {num[1]}")
    if dt and num:
        out.append(f"trend of {num[0]} over time")
    out += ["which columns have missing values", "summarize the data"]
    return out[:6]


# ------------------------------------------------------------------ validation & execution

ALLOWED_BUILTINS = set("abs all any bool dict enumerate filter float int isinstance len list map max min range "
                       "reversed round set sorted str sum tuple zip".split())
BANNED_ATTRS = set("read_csv read_pickle read_excel read_json read_parquet read_sql read_html read_table read_clipboard "
                   "to_pickle to_csv to_json to_excel to_parquet to_sql to_clipboard to_hdf to_feather to_html to_latex "
                   "to_markdown to_xml to_stata eval query load loads dump dumps system popen open style plot "
                   "hist boxplot".split())
BANNED_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.FunctionDef, ast.AsyncFunctionDef,
                ast.ClassDef, ast.With, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom, ast.Delete)


def validate_code(code: str) -> None:
    if len(code) > 4000:
        raise DataError("code too long")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise DataError(f"syntax error: {e.msg}")
    stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    stored |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.Lambda) for a in n.args.args}
    known = {"df", "pd", "np", "result", "True", "False", "None"} | ALLOWED_BUILTINS | stored
    for n in ast.walk(tree):
        if isinstance(n, BANNED_NODES):
            raise DataError(f"not allowed: {type(n).__name__}")
        if isinstance(n, ast.Attribute) and (n.attr.startswith("_") or n.attr in BANNED_ATTRS):
            raise DataError(f"attribute not allowed: {n.attr}")
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in known:
            raise DataError(f"name not allowed: {n.id}")
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and "__" in n.value:
            raise DataError("dunder strings not allowed")


def execute(df: pd.DataFrame, code: str, timeout: float = 15.0) -> dict:
    """Validate, then run in a separate `python -I` process with a timeout and memory cap.
    Defence in depth, not a hard sandbox: intended for your own data on your own machine."""
    validate_code(code)
    with tempfile.TemporaryDirectory() as d:
        pkl, src = os.path.join(d, "df.pkl"), os.path.join(d, "code.py")
        df.to_pickle(pkl)
        Path(src).write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(RUNNER), pkl, src], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise DataError(f"analysis timed out after {timeout:.0f}s")
    lines = [l for l in p.stdout.strip().splitlines() if l.startswith("{")]
    if not lines:
        raise DataError("analysis crashed: " + (p.stderr.strip().splitlines() or ["no output"])[-1][:200])
    out = json.loads(lines[-1])
    if out.get("kind") == "error":
        raise DataError(out["error"])
    return out


def auto_chart(out: dict) -> dict | None:
    if out.get("kind") != "table" or len(out["rows"]) < 2:
        return None
    cols, num, tmp, rows = out["columns"], out["numeric"], out["temporal"], out["rows"]
    if len(cols) >= 2 and num[1] and (tmp[0] or re.match(r"^\d{4}-\d{2}", str(rows[0][0]))) and not num[0]:
        return {"type": "line", "title": f"{cols[1]} over {cols[0]}", "labels": [str(r[0]) for r in rows], "values": [r[1] for r in rows]}
    if len(cols) >= 2 and not num[0] and num[1] and len(rows) <= 40:
        return {"type": "bar", "title": f"{cols[1]} by {cols[0]}", "labels": [str(r[0]) for r in rows], "values": [r[1] for r in rows]}
    if len(cols) == 2 and num[0] and num[1] and len(rows) >= 5:
        return {"type": "scatter", "title": f"{cols[1]} vs {cols[0]}", "xlabel": cols[0], "ylabel": cols[1],
                "points": [[r[0], r[1]] for r in rows if r[0] is not None and r[1] is not None]}
    return None


# ------------------------------------------------------------------ question -> code

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _find_cols(df: pd.DataFrame, q: str) -> list[str]:
    """Columns mentioned in q, in order of appearance (longest names first, whole-word, plural tolerant)."""
    nq, found = " " + _norm(q) + " ", []
    for c in sorted(df.columns, key=lambda c: -len(str(c))):
        n = _norm(str(c))
        m = re.search(rf"(?<=\s){re.escape(n)}(s|es)?(?=\s)", nq)
        if m:
            found.append((m.start(), c))
            nq = nq[:m.start()] + " " * (m.end() - m.start()) + nq[m.end():]
    return [c for _, c in sorted(found)]


AGG = [("median", "median"), ("average", "mean"), ("mean", "mean"), ("avg", "mean"), ("total", "sum"), ("sum", "sum"),
       ("highest", "max"), ("maximum", "max"), ("max", "max"), ("largest", "max"), ("lowest", "min"),
       ("minimum", "min"), ("min", "min"), ("smallest", "min")]


def rule_based(df: pd.DataFrame, question: str) -> dict | None:
    q = " " + question.lower().strip().rstrip("?.!") + " "
    cols = _find_cols(df, question)
    kinds = {c: kind_of(df[c]) for c in df.columns}
    num = [c for c in cols if kinds[c] == "numeric"]
    cat = [c for c in cols if kinds[c] in ("categorical", "boolean")]
    dt = [c for c in cols if kinds[c] == "datetime"]
    agg = next((v for k, v in AGG if re.search(rf"\b{k}\b", q)), None)
    top = re.search(r"\b(top|bottom|first|best|worst)\s+(\d+)\b", q)
    r = lambda code, why: {"code": code, "explanation": why, "generator": "rules"}

    if re.search(r"\b(how many|number of|count of)\s+(rows|records|entries|observations)\b", q) or "number of rows" in q:
        return r("result = len(df)", "Number of rows.")
    if re.search(r"\b(missing|null|nan|empty)\b", q):
        if cols:
            c = cols[0]
            return r(f"result = df[{c!r}].isna().sum()", f"Missing values in {c}.")
        return r("result = df.isna().sum().sort_values(ascending=False).reset_index(name='missing')", "Missing values per column.")
    if re.search(r"\b(correlat\w*|relationship)\b", q):
        if len(num) >= 2:
            a, b = num[:2]
            return r(f"result = df[[{a!r}, {b!r}]].corr().loc[{a!r}, {b!r}]", f"Pearson correlation between {a} and {b}.")
        return r("m = df.select_dtypes('number').corr()\nresult = m.round(2)", "Correlation matrix of numeric columns.")
    if dt and num and re.search(r"\b(trend|over time|monthly|by month|per month|yearly|by year|per year|daily|weekly)\b", q):
        freq = "YS" if re.search(r"year", q) else "W" if re.search(r"week", q) else "D" if re.search(r"dail", q) else "MS"
        fn = agg or "mean"
        return r(f"result = df.set_index({dt[0]!r})[{num[0]!r}].resample({freq!r}).{fn}().dropna().reset_index()",
                 f"{fn} of {num[0]} over time.")
    if num and (agg or top) and (cat or re.search(r"\b(by|per|for each|each|across)\b", q)):
        g = cat[0] if cat else None
        if g:
            fn = agg or "sum"
            n = int(top.group(2)) if top else None
            asc = bool(top and top.group(1) in ("bottom", "worst")) or (agg in ("min",) and not top)
            tail = f".sort_values(ascending={asc}).head({n})" if n else ".sort_values(ascending=False)"
            return r(f"result = df.groupby({g!r})[{num[0]!r}].{fn}(){tail}.reset_index()", f"{fn} of {num[0]} for each {g}.")
    if num and agg and not cat:
        return r(f"result = df[{num[0]!r}].{agg}()", f"{agg} of {num[0]}.")
    if top and cat and not num:
        return r(f"result = df[{cat[0]!r}].value_counts().head({int(top.group(2))}).reset_index()", f"Most frequent {cat[0]}.")
    if (re.search(r"\b(count|distribution|breakdown|how many|frequency|proportion|share|split)\b", q) or cat) and cat:
        pct = bool(re.search(r"\b(percent\w*|proportion|share)\b", q))
        body = f"df[{cat[0]!r}].value_counts(normalize=True).mul(100).round(1)" if pct else f"df[{cat[0]!r}].value_counts()"
        return r(f"result = {body}.reset_index()", f"Counts of {cat[0]}.")
    if re.search(r"\b(unique|distinct)\b", q) and cols:
        return r(f"result = df[{cols[0]!r}].nunique()", f"Number of distinct {cols[0]} values.")
    if re.search(r"\b(summar\w*|describe|overview|statistics|stats)\b", q):
        return r("result = df.describe(include='all').T.reset_index().round(2)", "Summary statistics.")
    return None


def _llm_code(df: pd.DataFrame, question: str, error: str | None = None, prev: str | None = None) -> dict | None:
    schema = "\n".join(f"- {c} ({df[c].dtype}); e.g. {[str(v) for v in df[c].dropna().unique()[:3]]}" for c in df.columns[:60])
    user = f"Table `df` has {len(df)} rows. Columns:\n{schema}\n\nQuestion: {question}"
    if error:
        user += f"\n\nYour previous code:\n{prev}\nfailed with: {error}\nFix it."
    text = llm.complete(
        "You answer data questions by writing pandas code. `df`, `pd`, `np` are predefined. No imports, no file or "
        "network access, no df.query/df.eval (use boolean indexing), no function definitions. Assign the final answer "
        "to `result` (a DataFrame, Series or scalar; for grouped results call .reset_index()). Reply with ONLY a JSON "
        'object: {"code": "...", "explanation": "one sentence"}.', user, max_tokens=500, temperature=0)
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
        return {"code": d["code"], "explanation": d.get("explanation", ""), "generator": "llm"} if d else None
    except (ValueError, KeyError):
        return None


def ask(df: pd.DataFrame, question: str) -> dict:
    """Plan -> validate -> execute (one automatic repair round for LLM code)."""
    plan = _llm_code(df, question) if llm.available() else None
    if plan is None:
        plan = rule_based(df, question)
    if plan is None:
        return {"ok": False, "error": ("I couldn't turn that into an analysis" + ("" if llm.available() else
                " without an LLM key. Set ANTHROPIC_API_KEY for free-form questions, or try one of the suggestions")
                + "."), "suggestions": suggest_questions(profile(df)["cols"])}
    try:
        out = execute(df, plan["code"])
    except DataError as e:
        if plan["generator"] != "llm":
            return {"ok": False, "error": str(e), "code": plan["code"]}
        fixed = _llm_code(df, question, str(e), plan["code"])
        if not fixed:
            return {"ok": False, "error": str(e), "code": plan["code"]}
        plan = fixed
        try:
            out = execute(df, plan["code"])
        except DataError as e2:
            return {"ok": False, "error": str(e2), "code": plan["code"]}
    return {"ok": True, **plan, "result": out, "chart": auto_chart(out)}
