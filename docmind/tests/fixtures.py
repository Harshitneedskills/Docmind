"""Synthetic test fixture with PLANTED topics (not real papers): lets us verify that topic
discovery recovers ground truth and that trend detection finds the topic we made grow."""
import random

TOPICS = {
    "vision": "image convolutional segmentation detection pixel visual object recognition camera resolution "
              "classification feature backbone augmentation scene depth video frame".split(),
    "language": "language token sentence translation corpus parsing semantic text word embedding dialogue "
                "summarization question answering grammar syntax vocabulary transformer".split(),
    "rl": "reinforcement policy reward agent environment exploration action trajectory value episode "
          "simulator control robot planning exploitation discount".split(),
    "graph": "graph node edge message passing molecule network topology community link adjacency "
             "neighbor spectral subgraph heterogeneous knowledge".split(),
    "privacy": "privacy differential federated attack adversarial robustness poisoning membership leakage "
               "encryption secure defense threat client gradient inversion".split(),
    "optim": "optimization convergence stochastic gradient regret convex bound minimization step "
             "momentum curvature smoothness lipschitz saddle landscape".split(),
}
FILLER = "we propose novel method results show approach experiments demonstrate performance state-of-the-art "
FILLER = (FILLER + "paper framework model study benchmark improvement baseline analysis").split()


def make_papers(n=360, months=12, seed=0, growing="rl"):
    """Returns [(topic, id, title, abstract, 'YYYY-MM-DD')]. `growing` goes from ~8% to ~40% share."""
    rnd, names, out = random.Random(seed), list(TOPICS), []
    for i in range(n):
        m = i * months // n  # month index 0..months-1
        frac = m / max(1, months - 1)
        w = {t: 1.0 for t in names}
        w[growing] = 0.4 + 4.0 * frac
        topic = rnd.choices(names, [w[t] for t in names])[0]
        words = TOPICS[topic]
        sents = []
        for _ in range(4):
            toks = [rnd.choice(words) if rnd.random() < 0.7 else rnd.choice(FILLER) for _ in range(14)]
            sents.append(" ".join(toks).capitalize() + ".")
        title = " ".join(rnd.sample(words, 4)).title()
        y, mo = 2024 + m // 12, m % 12 + 1
        out.append((topic, f"{y % 100:02d}{mo:02d}.{i:05d}", title, " ".join(sents), f"{y}-{mo:02d}-{rnd.randint(1, 28):02d}"))
    return out


def to_atom(rows) -> str:
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{pid}v1</id><published>{d}T10:00:00Z</published>"
        f"<title>{t}</title><summary>  {a}\n </summary><author><name>A. Author</name></author>"
        f'<arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="cs.LG"/></entry>'
        for _, pid, t, a, d in rows)
    return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'
