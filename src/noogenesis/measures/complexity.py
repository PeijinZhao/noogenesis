"""Lempel-Ziv complexity (Lempel & Ziv, 1976) and its PCI normalisation (Casali et al., 2013).

Both counters use the exhaustive-history parsing of Kaspar & Schuster (1987). Each new
phrase is the longest substring that already starts somewhere earlier, plus one symbol.
The earlier occurrence may overlap the phrase. Instead of the textbook quadratic scan,
matches are found with ``bytes.find``. Results are identical, and the speed is practical
for the million-symbol matrices produced by a 128 x 128 grid.
"""

from __future__ import annotations

import math

import numpy as np

_SEPARATOR = b"\xff"


def _to_bytes(symbols: np.ndarray) -> bytes:
    values = np.asarray(symbols).ravel()
    if values.size and (values.min() < 0 or values.max() > 254):
        raise ValueError("symbols must be integers in [0, 254]")
    return values.astype(np.uint8).tobytes()


def _longest_match(buf: bytes, start: int, limit: int) -> int:
    """Length of the longest prefix of ``buf[start:start + limit]`` starting before ``start``.

    The earlier occurrence may run into the prefix itself, as in LZ76.
    """
    k = 0
    pos = 0
    while k < limit:
        # An occurrence of length k + 1 that starts before `start` must end before start + k.
        p = buf.find(buf[start : start + k + 1], pos, start + k)
        if p < 0:
            break
        k += 1
        while k < limit and buf[p + k] == buf[start + k]:
            k += 1
        # Occurrences of the longer phrase are occurrences of the shorter one, and none of
        # those start in [pos, p), so the next search can resume after p.
        pos = p + 1
    return k


def lempel_ziv_complexity(sequence: np.ndarray) -> int:
    """Return the LZ76 complexity (number of phrases) of a 1-D symbol sequence.

    The first symbol is a phrase on its own, and a final incomplete phrase is counted.
    For example, ``0001101001000101`` parses as ``0.001.10.100.1000.101``, which gives 6.
    """
    buf = _to_bytes(sequence)
    n = len(buf)
    if n == 0:
        return 0
    count, i = 1, 1
    while i < n:
        i += _longest_match(buf, i, n - i) + 1
        count += 1
    return count


def lz_complexity_columns(matrix: np.ndarray) -> int:
    """Return the Lempel-Ziv complexity of a binary matrix parsed column by column.

    This is the counter used by the Perturbational Complexity Index (Casali et al., 2013),
    applied to a ``(sources, time)`` matrix. Each column (one time sample across all sources)
    is parsed in turn. Phrases never span two columns. A phrase may be copied from any earlier
    column or from earlier in its own column. The count reproduces the reference
    implementation exactly, including two conventions:

    * a copied phrase that reaches the end of a column is not counted, and
    * one extra phrase is counted when the last column ends.
    """
    data = np.asarray(matrix)
    if data.ndim != 2:
        raise ValueError(f"expected a 2-D (sources, time) matrix, got shape {data.shape}")
    n_rows, n_cols = data.shape
    if data.size == 0:
        return 0
    # Joining the columns with a byte that never occurs in the data lets one `find` search
    # every earlier column at once without ever matching across a column boundary.
    columns = [_to_bytes(data[:, j]) for j in range(n_cols)]
    buf = _SEPARATOR.join(columns)
    stride = n_rows + 1
    count = 1
    for j in range(n_cols):
        start = j * stride
        i = 1 if j == 0 else 0
        while i < n_rows:
            match = _longest_match(buf, start + i, n_rows - i)
            if i + match >= n_rows:
                break
            count += 1
            i += match + 1
    return count + 1


def binary_entropy(p: float) -> float:
    """Shannon entropy, in bits, of a binary source that emits 1 with probability ``p``."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def normalized_lz(complexity: int, n_symbols: int, p_one: float) -> float:
    """Normalise an LZ complexity by its asymptotic value for a random binary sequence.

    Returns ``complexity * log2(L) / (L * H(p))`` (Casali et al., 2013), where ``L`` is
    the number of symbols and ``H(p)`` the entropy of the fraction of ones. The result
    approaches 1 for long i.i.d. sequences. It is 0 when every symbol is the same.
    """
    if n_symbols < 2:
        return 0.0
    entropy = binary_entropy(p_one)
    if entropy == 0.0:
        return 0.0
    return complexity * math.log2(n_symbols) / (n_symbols * entropy)


def sort_by_activity(matrix: np.ndarray) -> np.ndarray:
    """Sort the rows of a ``(sources, time)`` matrix by total activity, least active first.

    The sort is stable. Sources with equal activity retain their input order, which
    can affect the phrase count.
    """
    data = np.asarray(matrix)
    return data[np.argsort(data.sum(axis=1), kind="stable")]


def pci_lz(matrix: np.ndarray) -> float:
    """Return the PCI of a binary ``(sources, time)`` matrix of significant responses.

    The steps follow Casali et al. (2013): sort sources by activity, count phrases with
    :func:`lz_complexity_columns`, and normalise with :func:`normalized_lz`.
    """
    ordered = sort_by_activity(np.asarray(matrix) != 0).astype(np.uint8)
    if ordered.size == 0:
        return 0.0
    return normalized_lz(lz_complexity_columns(ordered), ordered.size, float(ordered.mean()))
