"""Standalone worker (run with `python -I`): executes validated analysis code in a child process.
Usage: _runner.py <df.pkl> <code.py>.  Prints one JSON object on stdout."""
import json
import sys

try:  # best-effort memory cap (POSIX only)
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024 ** 3, 3 * 1024 ** 3))
except Exception:
    pass

import numpy as np
import pandas as pd

SAFE = {n: __builtins__.__dict__[n] if hasattr(__builtins__, "__dict__") else __builtins__[n] for n in
        "abs all any bool dict enumerate filter float int isinstance len list map max min range reversed round "
        "set sorted str sum tuple zip True False None".split() if n not in ("True", "False", "None")}


def py(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if x != x or x in (float("inf"), float("-inf")) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d") if x == x.normalize() else x.isoformat()
    if x is pd.NaT or x is None:
        return None
    if isinstance(x, (pd.Period,)):
        return str(x)
    return x if isinstance(x, (int, str, bool)) else str(x)


def main():
    df = pd.read_pickle(sys.argv[1])
    code = open(sys.argv[2], encoding="utf-8").read()
    env = {"__builtins__": SAFE, "df": df, "pd": pd, "np": np}
    exec(compile(code, "<analysis>", "exec"), env)
    if "result" not in env:
        raise ValueError("code must assign the answer to a variable named `result`")
    r = env["result"]
    if isinstance(r, pd.Series):
        r = r.rename(r.name if r.name is not None else "value").reset_index()
        if list(r.columns)[0] == "index":
            r = r.rename(columns={"index": "label"})
    elif isinstance(r, (dict, list, tuple)):
        r = pd.DataFrame(r) if (isinstance(r, list) or all(hasattr(v, "__len__") and not isinstance(v, str) for v in r.values())) \
            else pd.DataFrame({"key": list(r.keys()), "value": list(r.values())})
    if isinstance(r, pd.DataFrame):
        if isinstance(r.index, pd.MultiIndex) or r.index.name is not None or not isinstance(r.index, pd.RangeIndex):
            r = r.reset_index()
        r.columns = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in r.columns]
        total = len(r)
        r = r.head(300)
        out = {"kind": "table", "columns": list(r.columns), "total_rows": total,
               "numeric": [bool(pd.api.types.is_numeric_dtype(r[c]) and not pd.api.types.is_bool_dtype(r[c])) for c in r.columns],
               "temporal": [bool(pd.api.types.is_datetime64_any_dtype(r[c]) or isinstance(r[c].dtype, pd.PeriodDtype)) for c in r.columns],
               "rows": [[py(v) for v in row] for row in r.itertuples(index=False, name=None)]}
    else:
        out = {"kind": "scalar", "value": py(r)}
    print(json.dumps(out))


try:
    main()
except Exception as e:  # report cleanly to the parent
    print(json.dumps({"kind": "error", "error": f"{type(e).__name__}: {str(e)[:400]}"}))
