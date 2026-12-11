"""Construct the paper's distance-stratified split with random nonedges."""

import hashlib

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def _fill_nonedges(adjacency, pairs, count, rng):
    n = adjacency.shape[0]
    available = n * (n - 1) // 2 - adjacency.nnz // 2
    if count > available:
        raise ValueError("The spatial graph has too few nonedges for the requested split")
    while len(pairs) < count:
        i, j = rng.randint(0, n, size=2)
        if i != j and adjacency[i, j] == 0:
            pairs.add((min(i, j), max(i, j)))
    return np.asarray(list(pairs), dtype=np.int32).reshape(-1, 2)


def _advance_past_mixed_nonedges(adjacency, neighbors, count, rng):
    """Consume the same provisional draws as the original split generator."""
    n_hard = int(count * 0.7)
    n_random = count - n_hard
    n = adjacency.shape[0]
    hard = set()
    for _ in range(n_hard * 200):
        if len(hard) == n_hard:
            break
        i = rng.randint(0, n)
        start, end = adjacency.indptr[i:i + 2]
        candidates = list(neighbors[i] - set(adjacency.indices[start:end]))
        if candidates:
            j = candidates[rng.randint(0, len(candidates))]
            hard.add((min(i, j), max(i, j)))
    hard = _fill_nonedges(adjacency, hard, n_hard, rng)
    random = _fill_nonedges(adjacency, set(), n_random, rng)
    rng.permutation(len(hard) + len(random))


def make_spatial_split(adjacency, coords, sample_name):
    """Split a symmetric, loop-free adjacency and index every edge once."""
    seed = 42 + int(hashlib.md5(sample_name.encode()).hexdigest(), 16) % 10000
    rng = np.random.RandomState(seed)
    n = len(coords)
    upper = sparse.triu(adjacency, k=1, format="coo")
    edges = np.column_stack((upper.row, upper.col))
    distance = np.sqrt(np.sum((coords[edges[:, 0]] - coords[edges[:, 1]]) ** 2, axis=1))
    bins = np.percentile(distance, np.linspace(0, 100, 6))
    bins[-1] += 1e-8
    labels = np.digitize(distance, bins) - 1

    train, validation, test = [], [], []
    for bin_index in range(5):
        positive = edges[labels == bin_index]
        if len(positive) < 3:
            train.extend(positive.tolist())
            continue
        n_held_out = max(int(len(positive) * 0.1), 1)
        positive = positive[rng.permutation(len(positive))]
        validation.extend(positive[:n_held_out].tolist())
        test.extend(positive[n_held_out:2 * n_held_out].tolist())
        train.extend(positive[2 * n_held_out:].tolist())

    if not validation or not test:
        raise ValueError("The spatial graph has too few positive edges for the requested split")
    train = np.asarray(train, dtype=np.int32)
    knn = NearestNeighbors(n_neighbors=min(16, n), metric="euclidean").fit(coords)
    _, indices = knn.kneighbors(coords)
    neighbors = [set(row[1:].tolist()) for row in indices]
    for count in (len(validation), len(test)):
        _advance_past_mixed_nonedges(adjacency, neighbors, count, rng)
    val_neg = _fill_nonedges(adjacency, set(), len(validation), rng)
    val_neg = val_neg[rng.permutation(len(val_neg))]
    test_neg = _fill_nonedges(adjacency, set(), len(test), rng)
    test_neg = test_neg[rng.permutation(len(test_neg))]
    train_adj = sparse.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train[:, 0], train[:, 1])),
        shape=(n, n),
    )
    return {
        "train_edges_pos": train,
        "val_edges_pos": np.asarray(validation, dtype=np.int32),
        "test_edges_pos": np.asarray(test, dtype=np.int32),
        "val_edges_neg": val_neg,
        "test_edges_neg": test_neg,
        "adj_train": train_adj + train_adj.T,
        "adj_full": adjacency,
    }
