"""Measures search quality, and how often the assistant rightly answers or refuses."""
import json
import platform
from pathlib import Path

import numpy as np

from rag.corpus import build
from rag.search import Index


def ranks(index, items, method):
    ids = [p.id for p in index.passages]
    out = []
    for question, wanted in items:
        order = [ids[i] for i in index.rank(question, method)]
        out.append(min((order.index(w) + 1 for w in wanted if w in ids), default=len(ids)))
    return np.array(out)


def confidence(index, question):
    return max(c for _, c in index.search(question, 5))


def main():
    data = json.loads(Path("questions.json").read_text())
    known, unknown = data["answerable"], data["unanswerable"]
    # Settings are chosen on even-numbered questions. Every reported score uses the odd ones.
    passages, trials = build(), {}
    for boost in (1, 2, 3, 4):
        index = Index(passages, boost)
        for weight in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            index.weight = weight
            r = ranks(index, known[::2], "hybrid")
            trials[boost, weight] = ((1 / r).mean(), (r <= 5).mean())
    boost, weight = max(trials, key=trials.get)
    index = Index(passages, boost, weight)
    print("chosen settings:", {"boost": boost, "weight": weight})
    result = {"python": platform.python_version(), "passages": len(index.passages),
              "test_questions": len(known[1::2]), "settings": {"boost": boost, "weight": weight}, "search": {}}
    print(f"{len(index.passages)} passages, {len(known)} answerable and {len(unknown)} unanswerable questions\n")
    for method in ("keyword", "meaning", "hybrid"):
        r = ranks(index, known[1::2], method)
        row = {"hit@1": (r <= 1).mean(), "hit@5": (r <= 5).mean(), "mrr": (1 / r).mean()}
        result["search"][method] = {k: round(float(v), 3) for k, v in row.items()}
        print(f"{method:8}", result["search"][method])

    yes = np.array([confidence(index, q) for q, _ in known])
    no = np.array([confidence(index, q) for q in unknown])
    grid = np.linspace(0.05, 0.95, 91)
    score = [((yes[::2] >= t).mean() + (no[::2] < t).mean()) / 2 for t in grid]
    best = float(np.mean(grid[np.isclose(score, max(score))]))
    result["refusal"] = {"threshold": round(best, 2),
                         "answered_when_it_should": round(float((yes[1::2] >= best).mean()), 3),
                         "refused_when_it_should": round(float((no[1::2] < best).mean()), 3)}
    print("\nrefusal ", result["refusal"])
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
