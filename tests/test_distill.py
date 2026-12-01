import numpy as np
from scipy import sparse

from distill import soft_label_rows, soften


def test_soften_keeps_rows_summing_to_one_and_flattens():
    p = np.array([[0.9, 0.09, 0.01]])
    s = soften(p, t=2.0)
    assert np.isclose(s.sum(), 1)
    assert s[0, 0] < 0.9 and s[0, 2] > 0.01


def test_soft_label_rows_expand_top_k_with_weights():
    X = sparse.csr_matrix(np.eye(2))
    proba = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]])
    classes = np.array(["a", "b", "c"])
    Xs, y, w = soft_label_rows(X, proba, classes, k=2)
    assert Xs.shape[0] == 4
    assert list(y) == ["a", "b", "c", "b"]
    assert np.allclose(w, [0.6, 0.3, 0.7, 0.2])
