"""AutoML Studio: leakage-aware preprocessing, cross-validated model leaderboard, held-out test,
permutation importance, and a saved model you can query."""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, r2_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .analyst import kind_of

MAX_ROWS = 60_000
CV_ROWS = 12_000
SEED = 0


class AutoMLError(ValueError):
    pass


def detect_task(y: pd.Series) -> str:
    k = kind_of(y)
    if k in ("categorical", "boolean"):
        return "classification"
    if pd.api.types.is_numeric_dtype(y):
        nun = y.nunique()
        if nun <= 10 and np.allclose(y.dropna() % 1, 0):
            return "classification"
        return "regression"
    raise AutoMLError("target must be numeric or have a small set of categories")


def _purity(x: pd.Series, y: pd.Series) -> float:
    """Accuracy of predicting y by the majority label within each value of x (1.0 = x determines y)."""
    return float(pd.crosstab(x, y).max(axis=1).sum() / len(y))


def expand_dates(X: pd.DataFrame, date_cols: list[str]) -> pd.DataFrame:
    X = X.copy()
    for c in date_cols:
        d = pd.to_datetime(X[c], errors="coerce", format="mixed")
        X[f"{c}_year"], X[f"{c}_month"], X[f"{c}_dow"] = d.dt.year, d.dt.month, d.dt.dayofweek
        X = X.drop(columns=c)
    return X


def prepare(df: pd.DataFrame, target: str) -> dict:
    if target not in df.columns:
        raise AutoMLError(f"unknown column: {target}")
    df = df[df[target].notna()].reset_index(drop=True)
    if len(df) < 40:
        raise AutoMLError("need at least 40 rows with a known target")
    task = detect_task(df[target])
    y = df[target].astype(str) if task == "classification" else df[target].astype(float)
    notes, dropped, date_cols, keep = [], [], [], []
    for c in df.columns:
        if c == target:
            continue
        k = kind_of(df[c])
        if k in ("id", "text"):
            dropped.append({"column": c, "reason": "identifier / free text"})
        elif df[c].nunique(dropna=True) <= 1:
            dropped.append({"column": c, "reason": "constant"})
        elif df[c].isna().mean() > 0.7:
            dropped.append({"column": c, "reason": f"{100 * df[c].isna().mean():.0f}% missing"})
        elif k == "datetime":
            date_cols.append(c)
            keep.append(c)
        else:
            keep.append(c)
    leaks = []
    for c in list(keep):
        s = df[c]
        if c in date_cols:
            continue
        nun = s.nunique(dropna=True)
        if task == "classification" and nun <= min(50, 0.2 * len(df)):
            pur = _purity(s.astype(str).fillna("NA"), y)
            base = float(y.value_counts(normalize=True).iloc[0])
            if pur >= 0.995 and nun > 1:
                dropped.append({"column": c, "reason": f"leakage: determines the target {pur:.1%} of the time"})
                keep.remove(c)
                leaks.append(c)
                continue
            if pur >= 0.95 and pur > base + 0.1:
                notes.append(f"'{c}' predicts the target {pur:.0%} of the time on its own; check it is available at prediction time")
        elif task == "regression" and pd.api.types.is_numeric_dtype(s):
            r = abs(float(s.corr(y)))
            if r >= 0.999:
                dropped.append({"column": c, "reason": f"leakage: correlation {r:.3f} with the target"})
                keep.remove(c)
                leaks.append(c)
            elif r >= 0.95:
                notes.append(f"'{c}' has correlation {r:.2f} with the target; check it is available at prediction time")
    if not keep:
        raise AutoMLError("no usable feature columns left")
    if task == "classification":
        vc = y.value_counts()
        if len(vc) > 30:
            raise AutoMLError("too many target classes (>30)")
        if vc.min() < 5:
            raise AutoMLError(f"class '{vc.idxmin()}' has only {vc.min()} rows; need at least 5 per class")
        if vc.iloc[-1] / len(y) < 0.1:
            notes.append(f"imbalanced classes (smallest is {vc.iloc[-1] / len(y):.0%}); ranking uses macro-F1, not accuracy")
    if len(df) > MAX_ROWS:
        idx = df.sample(MAX_ROWS, random_state=SEED).index
        df, y = df.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)
        notes.append(f"sampled {MAX_ROWS:,} rows for speed")
    return {"task": task, "X": df[keep], "y": y, "date_cols": date_cols, "dropped": dropped, "notes": notes, "leaks": leaks}


def _pipe(model, Xe: pd.DataFrame, scale: bool) -> Pipeline:
    num = [c for c in Xe.columns if pd.api.types.is_numeric_dtype(Xe[c]) and not pd.api.types.is_bool_dtype(Xe[c])]
    cat = [c for c in Xe.columns if c not in num]
    nt = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    ct = ColumnTransformer([
        ("num", Pipeline(nt), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False))]), cat)])
    return Pipeline([("prep", ct), ("model", model)])


def _candidates(task: str) -> list[tuple[str, object, bool]]:
    if task == "classification":
        return [("Baseline (majority)", DummyClassifier(strategy="most_frequent"), False),
                ("Logistic regression", LogisticRegression(max_iter=2000), True),
                ("Random forest", RandomForestClassifier(200, n_jobs=-1, random_state=SEED), False),
                ("Gradient boosting", HistGradientBoostingClassifier(max_iter=200, random_state=SEED), False)]
    return [("Baseline (mean)", DummyRegressor(), False),
            ("Ridge regression", Ridge(alpha=1.0), True),
            ("Random forest", RandomForestRegressor(200, n_jobs=-1, random_state=SEED), False),
            ("Gradient boosting", HistGradientBoostingRegressor(max_iter=200, random_state=SEED), False)]


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if o != o else round(float(o), 5)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run(df: pd.DataFrame, target: str, progress, model_dir: Path, run_id: str) -> dict:
    t_all = time.time()
    prep = prepare(df, target)
    task, X, y = prep["task"], prep["X"], prep["y"]
    Xe = expand_dates(X, prep["date_cols"])
    strat = y if task == "classification" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=strat)
    Xtr_e = expand_dates(Xtr, prep["date_cols"])
    folds = (StratifiedKFold(5, shuffle=True, random_state=SEED) if task == "classification"
             else KFold(5, shuffle=True, random_state=SEED))
    binary = task == "classification" and y.nunique() == 2
    scoring = ({"accuracy": "accuracy", "f1_macro": "f1_macro", "roc_auc": "roc_auc" if binary else "roc_auc_ovr"}
               if task == "classification" else
               {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"})
    primary = "f1_macro" if task == "classification" else "r2"

    board, cands = [], _candidates(task)
    if len(Xtr_e) > CV_ROWS:  # select the model on a subsample; the winner is refit on all training rows
        sel = np.random.RandomState(SEED).choice(len(Xtr_e), CV_ROWS, replace=False)
        Xcv, ycv = Xtr_e.iloc[sel], ytr.iloc[sel]
        prep["notes"].append(f"model selection used a {CV_ROWS:,}-row sample for speed; the winner was refit on all {len(Xtr_e):,} training rows")
    else:
        Xcv, ycv = Xtr_e, ytr
    for i, (name, model, scale) in enumerate(cands):
        progress(0.05 + 0.65 * i / len(cands), f"cross-validating {name}")
        cv = cross_validate(_pipe(model, Xtr_e, scale), Xcv, ycv, cv=folds, scoring=scoring, n_jobs=1, error_score="raise")
        row = {"model": name, "fit_s": round(float(cv["fit_time"].mean()), 2)}
        for m in scoring:
            v = cv[f"test_{m}"]
            v = -v if m in ("rmse", "mae") else v
            row[m], row[m + "_std"] = float(v.mean()), float(v.std())
        board.append(row)
    best_row = max(board[1:], key=lambda r: r[primary])
    base_row = board[0]

    progress(0.75, f"refitting {best_row['model']} and testing on held-out data")
    name, model, scale = next(c for c in cands if c[0] == best_row["model"])
    pipe = _pipe(model, Xtr_e, scale).fit(Xtr_e, ytr)
    Xte_e = expand_dates(Xte, prep["date_cols"])
    pred = pipe.predict(Xte_e)
    base_pipe = _pipe(cands[0][1], Xtr_e, False).fit(Xtr_e, ytr)
    out = {"task": task, "target": target, "n_rows": len(X), "n_train": len(Xtr), "n_test": len(Xte),
           "features": list(X.columns), "dropped": prep["dropped"], "notes": prep["notes"], "primary": primary,
           "leaderboard": board, "best": best_row["model"], "cv_folds": 5}
    if task == "classification":
        classes = list(pipe.classes_)
        proba = pipe.predict_proba(Xte_e)
        auc = (roc_auc_score(yte, proba[:, 1]) if binary else
               roc_auc_score(yte, proba, multi_class="ovr", labels=classes))
        p, r, f, sup = precision_recall_fscore_support(yte, pred, labels=classes, zero_division=0)
        out["test"] = {"accuracy": accuracy_score(yte, pred), "f1_macro": f1_score(yte, pred, average="macro"), "roc_auc": auc,
                       "baseline_accuracy": accuracy_score(yte, base_pipe.predict(Xte_e)), "classes": classes,
                       "confusion": confusion_matrix(yte, pred, labels=classes).tolist(),
                       "per_class": [{"class": c, "precision": a, "recall": b, "f1": d, "support": int(s)}
                                     for c, a, b, d, s in zip(classes, p, r, f, sup)]}
        out["class_balance"] = {c: int((y == c).sum()) for c in classes}
    else:
        base_pred = base_pipe.predict(Xte_e)
        rmse = float(np.sqrt(np.mean((yte - pred) ** 2)))
        out["test"] = {"r2": r2_score(yte, pred), "rmse": rmse, "mae": mean_absolute_error(yte, pred),
                       "baseline_rmse": float(np.sqrt(np.mean((yte - base_pred) ** 2))),
                       "target_mean": float(y.mean()), "target_std": float(y.std())}
        k = np.random.RandomState(SEED).choice(len(yte), min(300, len(yte)), replace=False)
        out["scatter"] = [[float(yte.iloc[i]), float(pred[i])] for i in k]

    progress(0.88, "permutation importance")
    sub = np.random.RandomState(SEED).choice(len(Xte), min(1500, len(Xte)), replace=False)
    Xs = Xte.iloc[sub]
    pi = permutation_importance(Pipeline([("exp", _Expand(prep["date_cols"])), ("pipe", pipe)]), Xs, yte.iloc[sub],
                                scoring="f1_macro" if task == "classification" else "r2", n_repeats=5, random_state=SEED, n_jobs=1)
    order = np.argsort(-pi.importances_mean)[:15]
    out["importance"] = [{"feature": X.columns[i], "mean": float(pi.importances_mean[i]), "std": float(pi.importances_std[i])}
                         for i in order]

    # schema for the "try it" form
    schema = []
    for c in X.columns:
        s = X[c]
        if c in prep["date_cols"]:
            schema.append({"name": c, "type": "date", "default": str(s.dropna().iloc[0])[:10]})
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            schema.append({"name": c, "type": "num", "default": float(s.median()), "min": float(s.min()), "max": float(s.max())})
        else:
            vc = s.astype(str).value_counts()
            schema.append({"name": c, "type": "cat", "default": str(vc.index[0]), "options": list(vc.index[:30])})
    out["schema"] = schema
    out["examples"] = [{k: (None if pd.isna(v) else (str(v)[:10] if k in prep["date_cols"] else (float(v) if isinstance(v, (int, float, np.number)) and not isinstance(v, bool) else str(v)))) for k, v in r.items()} for r in X.sample(min(6, len(X)), random_state=SEED).to_dict("records")]
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipe": pipe, "date_cols": prep["date_cols"], "features": list(X.columns), "task": task,
                 "target": target}, model_dir / f"{run_id}.joblib")
    out["train_seconds"] = round(time.time() - t_all, 1)
    out["run_id"] = run_id
    return _py(out)


class _Expand:
    """sklearn-compatible date expander so permutation importance works on raw columns."""

    def __init__(self, date_cols):
        self.date_cols = date_cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return expand_dates(X, self.date_cols)

    def get_params(self, deep=True):
        return {"date_cols": self.date_cols}

    def set_params(self, **p):
        return self

    def __sklearn_is_fitted__(self):
        return True


def predict(model_dir: Path, run_id: str, row: dict) -> dict:
    p = model_dir / f"{run_id}.joblib"
    if not p.exists():
        raise AutoMLError("unknown model")
    m = joblib.load(p)
    X = pd.DataFrame([{c: (row.get(c) if row.get(c) not in ("", None) else np.nan) for c in m["features"]}])
    for c in m["features"]:
        if c not in m["date_cols"]:
            try:
                X[c] = pd.to_numeric(X[c])
            except (ValueError, TypeError):
                pass
    X = expand_dates(X, m["date_cols"])
    pipe = m["pipe"]
    if m["task"] == "classification":
        proba = pipe.predict_proba(X)[0]
        order = np.argsort(-proba)[:5]
        return {"prediction": str(pipe.classes_[order[0]]),
                "probabilities": [{"class": str(pipe.classes_[i]), "p": round(float(proba[i]), 4)} for i in order]}
    return {"prediction": round(float(pipe.predict(X)[0]), 4)}
