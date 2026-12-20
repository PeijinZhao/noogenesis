import numpy as np
import pytest

from noogenesis.measures import (
    binary_entropy,
    lempel_ziv_complexity,
    lz_complexity_columns,
    normalized_lz,
    pci_lz,
    sort_by_activity,
)


def kaspar_schuster(sequence) -> int:
    """Textbook quadratic LZ76 counter (Kaspar & Schuster, 1987), used as a reference."""
    s = list(sequence)
    n = len(s)
    if n < 2:
        return n
    i, k, start, count, k_max = 0, 1, 1, 1, 1
    while True:
        if s[i + k - 1] == s[start + k - 1]:
            k += 1
            if start + k > n:
                return count + 1
        else:
            k_max = max(k_max, k)
            i += 1
            if i == start:
                count += 1
                start += k_max
                if start + 1 > n:
                    return count
                i, k, k_max = 0, 1, 1
            else:
                k = 1


def reference_columns(matrix) -> int:
    """Step-by-step transcription of the column-wise counter used for PCI (Casali et al., 2013).

    r is the current column, q the column being searched, i the start of the phrase within
    column r and k its length. All indices except i are 1-based, as in the original.
    """
    data = np.asarray(matrix, dtype=np.uint8)
    n_rows, n_cols = data.shape
    cols = [data[:, j].tobytes() for j in range(n_cols)]
    c, r, q, k, i = 1, 1, 1, 1, 1
    while True:
        a = i + k - 1 if q == r else n_rows
        if cols[r - 1][i : i + k] in cols[q - 1][:a]:
            k += 1
            if i + k > n_rows:
                r += 1
                if r > n_cols:
                    return c + 1
                i, q, k = 0, r - 1, 1
        else:
            q -= 1
            if q < 1:
                c += 1
                i += k
                if i + 1 > n_rows:
                    r += 1
                    if r > n_cols:
                        return c + 1
                    i, q, k = 0, r - 1, 1
                else:
                    q, k = r, 1


def test_textbook_example():
    # Lempel & Ziv (1976): 0 . 001 . 10 . 100 . 1000 . 101
    seq = [int(ch) for ch in "0001101001000101"]
    assert lempel_ziv_complexity(seq) == 6
    assert kaspar_schuster(seq) == 6


@pytest.mark.parametrize(
    ("seq", "expected"), [([], 0), ([1], 1), ([0, 0], 2), ([0, 1], 2), ([0] * 50, 2)]
)
def test_edge_cases(seq, expected):
    assert lempel_ziv_complexity(np.array(seq, dtype=int)) == expected


@pytest.mark.parametrize("seed", range(20))
def test_matches_kaspar_schuster_on_random_sequences(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    alphabet = int(rng.integers(2, 4))
    p = rng.dirichlet(np.ones(alphabet))
    seq = rng.choice(alphabet, size=n, p=p)
    assert lempel_ziv_complexity(seq) == kaspar_schuster(seq)


@pytest.mark.parametrize("period", [1, 2, 3, 7])
def test_matches_kaspar_schuster_on_periodic_sequences(period):
    rng = np.random.default_rng(period)
    seq = np.tile(rng.integers(0, 2, period), 40)
    assert lempel_ziv_complexity(seq) == kaspar_schuster(seq)


@pytest.mark.parametrize("seed", range(30))
def test_columns_match_reference_counter(seed):
    rng = np.random.default_rng(seed)
    rows, cols = int(rng.integers(2, 40)), int(rng.integers(1, 15))
    density = rng.choice([0.02, 0.2, 0.5, 0.9])
    matrix = (rng.random((rows, cols)) < density).astype(np.uint8)
    if seed % 2:
        matrix = sort_by_activity(matrix)
    assert lz_complexity_columns(matrix) == reference_columns(matrix)


def test_columns_match_reference_on_structured_matrices():
    blank = np.zeros((30, 8), dtype=np.uint8)
    full = np.ones((30, 8), dtype=np.uint8)
    stripes = np.tile(np.array([[0], [1]], dtype=np.uint8), (15, 8))
    spreading = np.zeros((30, 8), dtype=np.uint8)
    for t in range(8):
        spreading[: 3 * (t + 1), t] = 1
    for matrix in (blank, full, stripes, spreading):
        assert lz_complexity_columns(matrix) == reference_columns(matrix)


def test_columns_rejects_non_matrix():
    with pytest.raises(ValueError):
        lz_complexity_columns(np.zeros(5))


def test_binary_entropy():
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.0) == 0.0
    assert binary_entropy(1.0) == 0.0
    assert binary_entropy(0.1) == pytest.approx(binary_entropy(0.9))


def test_normalized_lz_of_iid_sequence_is_close_to_one():
    rng = np.random.default_rng(0)
    seq = rng.integers(0, 2, 50_000)
    value = normalized_lz(lempel_ziv_complexity(seq), seq.size, float(seq.mean()))
    assert 0.9 < value < 1.15


def test_normalized_lz_is_zero_without_variation():
    assert normalized_lz(2, 100, 0.0) == 0.0
    assert normalized_lz(2, 100, 1.0) == 0.0
    assert normalized_lz(1, 1, 0.5) == 0.0


def test_sort_by_activity_is_ascending_and_stable():
    matrix = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0, 0]])
    ordered = sort_by_activity(matrix)
    np.testing.assert_array_equal(ordered, matrix[[3, 1, 2, 0]])


def test_pci_lz_ignores_row_order_when_activities_differ():
    rng = np.random.default_rng(3)
    matrix = np.zeros((12, 20), dtype=np.uint8)
    for row in range(12):
        matrix[row, rng.choice(20, size=row + 1, replace=False)] = 1
    shuffled = matrix[rng.permutation(12)]
    assert pci_lz(shuffled) == pytest.approx(pci_lz(matrix))


def test_pci_lz_separates_random_from_regular_responses():
    rng = np.random.default_rng(1)
    random = (rng.random((200, 100)) < 0.5).astype(np.uint8)
    regular = np.zeros((200, 100), dtype=np.uint8)
    regular[:100] = 1
    assert pci_lz(random) > 0.8
    assert pci_lz(regular) < 0.05
    assert pci_lz(np.zeros((200, 100))) == 0.0
