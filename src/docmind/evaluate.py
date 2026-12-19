"""Offline evaluation: retrieval ablation + abstention quality.

    python -m docmind.evaluate            # prints table, writes results/metrics.json
"""
import json
import math
import sys
from pathlib import Path

from .corpus import load_chunks
from .generate import answer
from .pipeline import MODES, Index

ROOT = Path(__file__).resolve().parents[2]


def load_eval(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def retrieval_metrics(index: Index, items: list[dict], mode: str) -> dict:
    r1 = r3 = r5 = mrr = ndcg = 0.0
    for it in items:
        ranked = index.doc_ranking(it["q"], mode, k=10)
        if it["gold"] in ranked:
            rank = ranked.index(it["gold"]) + 1
            r1 += rank <= 1
            r3 += rank <= 3
            r5 += rank <= 5
            mrr += 1 / rank
            ndcg += 1 / math.log2(rank + 1) if rank <= 5 else 0
    n = len(items)
    return {"recall@1": r1 / n, "recall@3": r3 / n, "recall@5": r5 / n, "mrr": mrr / n, "ndcg@5": ndcg / n}


def abstention_metrics(index: Index, items: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    for it in items:
        hits = index.search(it["q"], k=5, mode="hybrid_rerank")
        abstained = answer(it["q"], hits, len(index.chunks))["abstained"]
        unanswerable = it["gold"] is None
        tp += abstained and unanswerable
        fn += (not abstained) and unanswerable
        fp += abstained and not unanswerable
        tn += (not abstained) and not unanswerable
    return {"abstain_precision": tp / (tp + fp) if tp + fp else 1.0,
            "abstain_recall": tp / (tp + fn) if tp + fn else 1.0,
            "answerable_kept": tn / (tn + fp) if tn + fp else 1.0}


def run(corpus: Path = ROOT / "data" / "corpus", eval_path: Path = ROOT / "data" / "eval.jsonl",
        hard_path: Path = ROOT / "data" / "eval_hard.jsonl") -> dict:
    index = Index(load_chunks(corpus))
    items = load_eval(eval_path)
    answerable = [i for i in items if i["gold"]]
    return {
        "n_chunks": len(index.chunks),
        "n_docs": len({c.doc_id for c in index.chunks}),
        "n_answerable": len(answerable),
        "n_unanswerable": len(items) - len(answerable),
        "retrieval": {m: retrieval_metrics(index, answerable, m) for m in MODES},
        "retrieval_hard": {m: retrieval_metrics(index, load_eval(hard_path), m) for m in MODES},
        "abstention": abstention_metrics(index, items),
    }


def to_markdown(res: dict) -> str:
    cols = ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"]
    lines = []
    for title, key in (("Standard questions", "retrieval"), ("Hard paraphrases (low lexical overlap)", "retrieval_hard")):
        lines += [f"**{title}**", "", "| Retriever | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for mode, m in res[key].items():
            lines.append(f"| {mode} | " + " | ".join(f"{m[c]:.3f}" for c in cols) + " |")
        lines.append("")
    a = res["abstention"]
    lines.append("")
    lines.append(f"Abstention: precision {a['abstain_precision']:.2f}, recall {a['abstain_recall']:.2f}, "
                 f"answerable questions kept {a['answerable_kept']:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    res = run()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / "metrics.md").write_text(md + "\n")
    print(f"{res['n_docs']} docs / {res['n_chunks']} chunks / "
          f"{res['n_answerable']} answerable + {res['n_unanswerable']} unanswerable questions\n")
    print(md)
    sys.exit(0)
