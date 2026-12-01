"""Explain the student model's decision word by word.

The student is a linear model, so its score for a team is a sum: for each word
stem in the complaint, (how strongly that stem appears) x (how much the model
links that stem to the team). That makes each word's push toward or away from
the chosen team exact, not an approximation.
"""
import re

import numpy as np

from rag.index import analyze

WORD = re.compile(r"\[?[A-Za-z][A-Za-z0-9']*\]?|[^A-Za-z\[]+")


def word_contributions(student, text, label):
    """Return [(piece_of_text, contribution)] covering the whole text in order."""
    features, clf = student[:-1], student[-1]
    hasher = features[0]
    x = features.transform([text]).tocsr()
    weights = clf.coef_[list(clf.classes_).index(label)]
    values = dict(zip(x.indices, x.data))

    out = []
    for piece in WORD.findall(text):
        stems = analyze(piece)
        if not stems:
            out.append((piece, 0.0))
            continue
        idx = hasher.transform([piece]).indices
        out.append((piece, float(sum(values.get(i, 0) * weights[i] for i in idx))))
    return out


def top_drivers(contribs, n=6):
    """Strongest distinct words pushing toward the label."""
    seen, best = set(), []
    for word, c in sorted(contribs, key=lambda t: -t[1]):
        key = word.lower()
        if c <= 0 or key in seen:
            continue
        seen.add(key)
        best.append((word, c))
        if len(best) == n:
            break
    return best


def predict_with_scores(student, text, k=3):
    proba = student.predict_proba([text])[0]
    order = np.argsort(-proba)[:k]
    return [(student.classes_[i], float(proba[i])) for i in order]
