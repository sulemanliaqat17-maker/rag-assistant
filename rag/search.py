"""Keyword search (BM25), meaning-based search (LSA) and a blend of the two."""
import math
import re
from collections import Counter, defaultdict

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

STOP = set("""a an and are as at be by can do does for from get how i if in into is it its me my of on or
so that the them then there this to use using want way what when which with you your""".split())


def stem(word):
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, docs, k1=1.4, b=0.6):
        self.k1, self.b = k1, b
        self.length = np.array([len(d) for d in docs], dtype=float)
        self.average = self.length.mean()
        self.postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for word, count in Counter(doc).items():
                self.postings[word].append((i, count))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()}

    def scores(self, query):
        out = np.zeros(len(self.length))
        for word in set(query):
            for i, count in self.postings.get(word, ()):
                norm = self.k1 * (1 - self.b + self.b * self.length[i] / self.average)
                out[i] += self.idf[word] * count * (self.k1 + 1) / (count + norm)
        return out

    def coverage(self, query, doc_index):
        """Share of the question's information that one passage contains (0 to 1)."""
        words = set(query)
        unseen = math.log(1 + len(self.length))
        total = sum(self.idf.get(w, unseen) for w in words)
        found = sum(self.idf[w] for w in words
                    if any(i == doc_index for i, _ in self.postings.get(w, ())))
        return found / total if total else 0.0


class Index:
    def __init__(self, passages, boost=4, weight=0.3, dimensions=200, seed=0):
        """boost repeats the name and first sentence; weight is the say that meaning-based search gets."""
        self.passages, self.weight = passages, weight
        docs = [tokens((p.id.replace(".", " ").replace("_", " ") + " " + re.split(r"\.\s|\n\n", p.text)[0] + " ") * boost
                       + p.text) for p in passages]
        self.bm25 = BM25(docs)
        self.tfidf = TfidfVectorizer(analyzer=lambda d: d, sublinear_tf=True, min_df=2)
        matrix = self.tfidf.fit_transform(docs)
        self.svd = TruncatedSVD(min(dimensions, min(matrix.shape) - 1), random_state=seed)
        self.vectors = normalize(self.svd.fit_transform(matrix))

    def rank(self, question, method="hybrid"):
        q = tokens(question)
        keyword = np.argsort(-self.bm25.scores(q), kind="stable")
        if method == "keyword":
            return keyword
        vector = normalize(self.svd.transform(self.tfidf.transform([q])))
        meaning = np.argsort(-(self.vectors @ vector[0]), kind="stable")
        if method == "meaning":
            return meaning
        fused = np.zeros(len(self.passages))  # reciprocal rank fusion
        for order, share in ((keyword, 1 - self.weight), (meaning, self.weight)):
            fused[order] += share / (60 + np.arange(1, len(order) + 1))
        return np.argsort(-fused, kind="stable")

    def search(self, question, k=5, method="hybrid"):
        q = tokens(question)
        return [(self.passages[i], self.bm25.coverage(q, i)) for i in self.rank(question, method)[:k]]
