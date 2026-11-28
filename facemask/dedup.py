"""Near-duplicate detection with perceptual hashes + union-find grouping.

Public mask datasets are full of re-saved, re-cropped and flipped copies
("0_0_0 copy 12.jpg"). If copies land on both sides of a train/test split the
test score mostly measures memorisation, so splits are made over groups.
"""
import cv2
import numpy as np


def dhash(img_bgr, size=8):
    """64-bit difference hash of a grayscale thumbnail."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hash_pair(img_bgr):
    """Hash of the image and of its mirror, so flipped copies also match."""
    return dhash(img_bgr), dhash(cv2.flip(img_bgr, 1))


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x):
    return _POP8[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1)


def near_duplicate_pairs(hashes, flip_hashes=None, max_dist=6, chunk=2048):
    """All index pairs (i < j) whose hash Hamming distance is <= max_dist."""
    h = np.asarray(hashes, dtype=np.uint64)
    hf = h if flip_hashes is None else np.asarray(flip_hashes, dtype=np.uint64)
    n = len(h)
    pairs = []
    for s in range(0, n, chunk):
        a = h[s:s + chunk, None]
        d = np.minimum(_popcount64(a ^ h[None, :]), _popcount64(a ^ hf[None, :]))
        ii, jj = np.nonzero(d <= max_dist)
        ii = ii + s
        keep = ii < jj
        pairs.extend(zip(ii[keep].tolist(), jj[keep].tolist()))
    return pairs


def thumb(img_bgr, size=32):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    t = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def verify_pairs(pairs, thumbs, thumbs_flipped, min_corr=0.92):
    """Second check on hash candidates. 64-bit hashes alone over-match on
    tiny blurry crops and on very symmetric frontal faces, and union-find then
    chains those mistakes into one giant group."""
    keep = []
    for i, j in pairs:
        c = max(float(thumbs[i] @ thumbs[j]), float(thumbs[i] @ thumbs_flipped[j]))
        if c >= min_corr:
            keep.append((i, j))
    return keep


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def merge_groups(base_groups, pairs):
    """Union pre-assigned groups (identity, source image, ...) with hash pairs."""
    n = len(base_groups)
    uf = UnionFind(n)
    first = {}
    for i, g in enumerate(base_groups):
        if g in first:
            uf.union(first[g], i)
        else:
            first[g] = i
    for i, j in pairs:
        uf.union(i, j)
    return [uf.find(i) for i in range(n)]
