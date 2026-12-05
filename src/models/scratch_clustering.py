"""Implementasi manual 3 algoritma clustering (K-Means++, DBSCAN, GMM) tanpa library ML/NumPy.

Modul ini hanya menggunakan Python Standard Library (`math`, `random`, `collections`, `json`)
sehingga seluruh proses training (`fit`) maupun testing/inference (`predict`) berjalan murni
tanpa `scikit-learn`, `scipy`, ataupun `numpy`.

Algoritma yang disediakan:
1. `ScratchPreprocessor` : Upper-capping (winsorizing batas atas), `log1p`, dan Z-score scaling.
2. `ScratchKMeans`       : K-Means++ multi-start dengan jarak Euclidean kuadrat.
3. `ScratchDBSCAN`       : DBSCAN dengan Grid-Based Spatial Hashing berlebar sel `eps / sqrt(d)`
                           (core-cell fast path: sel dengan >= min_samples titik otomatis menjadi
                           core clique) agar sangat cepat pada 90.000+ titik tanpa library.
4. `ScratchGMM`          : Gaussian Mixture Model (diagonal covariance) dengan algoritma
                           Expectation-Maximization (EM), Log-Sum-Exp trick, BIC/AIC,
                           dan `predict_proba()`.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _to_float_tuples(X: Sequence[Sequence[float]]) -> List[Tuple[float, ...]]:
    """Mengonversi input 2D menjadi list of tuple float murni (akses indeks lebih cepat di Python)."""
    return [tuple(float(v) for v in row) for row in X]


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return total


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Urutan nilai kosong saat menghitung kuantil.")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


class ScratchPreprocessor:
    """Pipeline preprocessing manual: Upper-Capping -> log1p -> Z-score (ddof=0)."""

    def __init__(
        self,
        feature_names: Sequence[str],
        cap_features: Sequence[str] = (),
        log_features: Sequence[str] = (),
        cap_quantile: float = 0.995,
        fixed_caps: Optional[Dict[str, float]] = None,
    ) -> None:
        self.feature_names: List[str] = list(feature_names)
        self.cap_features: List[str] = list(cap_features)
        self.log_features: List[str] = list(log_features)
        self.cap_quantile: float = float(cap_quantile)
        self.fixed_caps: Dict[str, float] = dict(fixed_caps or {})

        self.upper_caps_: Dict[str, float] = {}
        self.means_: Dict[str, float] = {}
        self.stds_: Dict[str, float] = {}

    def fit(self, rows: Sequence[Sequence[float]]) -> "ScratchPreprocessor":
        data = _to_float_tuples(rows)
        n = len(data)
        if n == 0:
            raise ValueError("Data latih tidak boleh kosong.")

        self.upper_caps_ = {}
        self.means_ = {}
        self.stds_ = {}

        for j, col in enumerate(self.feature_names):
            col_vals = [row[j] for row in data]

            if col in self.fixed_caps:
                cap = float(self.fixed_caps[col])
                self.upper_caps_[col] = cap
                col_vals = [v if v <= cap else cap for v in col_vals]
            elif col in self.cap_features:
                cap = _quantile_sorted(sorted(col_vals), self.cap_quantile)
                self.upper_caps_[col] = cap
                col_vals = [v if v <= cap else cap for v in col_vals]

            if col in self.log_features:
                log1p = math.log1p
                col_vals = [log1p(v if v > 0.0 else 0.0) for v in col_vals]

            mean_val = sum(col_vals) / n
            var_val = sum((v - mean_val) ** 2 for v in col_vals) / n
            std_val = math.sqrt(var_val)
            self.means_[col] = mean_val
            self.stds_[col] = std_val if std_val > 1e-12 else 1.0

        return self

    def transform(self, rows: Sequence[Sequence[float]]) -> List[List[float]]:
        data = _to_float_tuples(rows)
        n_features = len(self.feature_names)
        caps = [self.upper_caps_.get(col) for col in self.feature_names]
        use_log = [col in self.log_features for col in self.feature_names]
        means = [self.means_[col] for col in self.feature_names]
        inv_stds = [1.0 / self.stds_[col] for col in self.feature_names]
        log1p = math.log1p

        out: List[List[float]] = []
        for row in data:
            if len(row) != n_features:
                raise ValueError(
                    f"Jumlah fitur ({len(row)}) tidak sesuai dengan preprocessor ({n_features})."
                )
            scaled_row: List[float] = []
            for j in range(n_features):
                val = row[j]
                cap = caps[j]
                if cap is not None and val > cap:
                    val = cap
                if use_log[j]:
                    val = log1p(val if val > 0.0 else 0.0)
                scaled_row.append((val - means[j]) * inv_stds[j])
            out.append(scaled_row)
        return out

    def fit_transform(self, rows: Sequence[Sequence[float]]) -> List[List[float]]:
        return self.fit(rows).transform(rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "cap_features": list(self.cap_features),
            "log_features": list(self.log_features),
            "cap_quantile": self.cap_quantile,
            "fixed_caps": dict(self.fixed_caps),
            "upper_caps": dict(self.upper_caps_),
            "means": dict(self.means_),
            "stds": dict(self.stds_),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ScratchPreprocessor":
        obj = cls(
            feature_names=payload["feature_names"],
            cap_features=payload.get("cap_features", ()),
            log_features=payload.get("log_features", ()),
            cap_quantile=payload.get("cap_quantile", 0.995),
            fixed_caps=payload.get("fixed_caps", {}),
        )
        obj.upper_caps_ = {k: float(v) for k, v in payload.get("upper_caps", {}).items()}
        obj.means_ = {k: float(v) for k, v in payload["means"].items()}
        obj.stds_ = {k: float(v) for k, v in payload["stds"].items()}
        return obj


class ScratchKMeans:
    """Implementasi manual K-Means dengan inisialisasi K-Means++ (Pure Python)."""

    def __init__(
        self,
        n_clusters: int = 5,
        n_init: int = 3,
        max_iter: int = 50,
        tol: float = 1e-4,
        random_state: int = 42,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters harus >= 1.")
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = int(random_state)

        self.centroids_: List[List[float]] = []
        self.labels_: List[int] = []
        self.inertia_: float = math.inf
        self.n_iter_: int = 0

    def _init_kmeans_pp(
        self,
        data: List[Tuple[float, ...]],
        rng: random.Random,
    ) -> List[Tuple[float, ...]]:
        n = len(data)
        d = len(data[0])
        # Gunakan sampel representatif (maks 10.000 titik) untuk pemilihan probabilistik K-Means++
        # agar inisialisasi jauh lebih cepat tanpa mengurangi kualitas sebaran centroid awal.
        sample = data if n <= 10000 else [data[rng.randrange(n)] for _ in range(10000)]
        ns = len(sample)

        first = sample[rng.randrange(ns)]
        centroids: List[Tuple[float, ...]] = [first]
        min_sq_dists = [_sq_dist(row, first) for row in sample]

        for _ in range(1, self.n_clusters):
            total_dist = sum(min_sq_dists)
            if total_dist <= 1e-12:
                centroids.append(sample[rng.randrange(ns)])
                continue

            threshold = rng.random() * total_dist
            cumulative = 0.0
            chosen_idx = ns - 1
            for i, d2 in enumerate(min_sq_dists):
                cumulative += d2
                if cumulative >= threshold:
                    chosen_idx = i
                    break

            new_center = sample[chosen_idx]
            centroids.append(new_center)
            if len(centroids) == self.n_clusters:
                break

            for i, row in enumerate(sample):
                d2 = _sq_dist(row, new_center)
                if d2 < min_sq_dists[i]:
                    min_sq_dists[i] = d2

        return centroids

    @staticmethod
    def _assign_step(
        data: List[Tuple[float, ...]],
        centroids: List[Tuple[float, ...]],
        d: int,
    ) -> Tuple[List[int], List[List[float]], List[int], float]:
        k = len(centroids)
        n = len(data)
        labels = [0] * n
        sums = [[0.0] * d for _ in range(k)]
        counts = [0] * k
        inertia = 0.0
        inf = math.inf

        if d == 3:
            for i, (x0, x1, x2) in enumerate(data):
                best_c = 0
                best_d2 = inf
                for c_idx, (c0, c1, c2) in enumerate(centroids):
                    d0 = x0 - c0
                    d1 = x1 - c1
                    d2 = x2 - c2
                    dist2 = d0 * d0 + d1 * d1 + d2 * d2
                    if dist2 < best_d2:
                        best_d2 = dist2
                        best_c = c_idx
                labels[i] = best_c
                inertia += best_d2
                counts[best_c] += 1
                s = sums[best_c]
                s[0] += x0
                s[1] += x1
                s[2] += x2
        elif d == 4:
            for i, (x0, x1, x2, x3) in enumerate(data):
                best_c = 0
                best_d2 = inf
                for c_idx, (c0, c1, c2, c3) in enumerate(centroids):
                    d0 = x0 - c0
                    d1 = x1 - c1
                    d2 = x2 - c2
                    d3 = x3 - c3
                    dist2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                    if dist2 < best_d2:
                        best_d2 = dist2
                        best_c = c_idx
                labels[i] = best_c
                inertia += best_d2
                counts[best_c] += 1
                s = sums[best_c]
                s[0] += x0
                s[1] += x1
                s[2] += x2
                s[3] += x3
        elif d == 5:
            for i, (x0, x1, x2, x3, x4) in enumerate(data):
                best_c = 0
                best_d2 = inf
                for c_idx, (c0, c1, c2, c3, c4) in enumerate(centroids):
                    d0 = x0 - c0
                    d1 = x1 - c1
                    d2 = x2 - c2
                    d3 = x3 - c3
                    d4 = x4 - c4
                    dist2 = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4
                    if dist2 < best_d2:
                        best_d2 = dist2
                        best_c = c_idx
                labels[i] = best_c
                inertia += best_d2
                counts[best_c] += 1
                s = sums[best_c]
                s[0] += x0
                s[1] += x1
                s[2] += x2
                s[3] += x3
                s[4] += x4
        else:
            for i, row in enumerate(data):
                best_c = 0
                best_d2 = inf
                for c_idx, ctr in enumerate(centroids):
                    dist2 = 0.0
                    for j in range(d):
                        diff = row[j] - ctr[j]
                        dist2 += diff * diff
                    if dist2 < best_d2:
                        best_d2 = dist2
                        best_c = c_idx
                labels[i] = best_c
                inertia += best_d2
                counts[best_c] += 1
                s = sums[best_c]
                for j in range(d):
                    s[j] += row[j]

        return labels, sums, counts, inertia

    def fit(self, X: Sequence[Sequence[float]]) -> "ScratchKMeans":
        data = _to_float_tuples(X)
        n = len(data)
        if n < self.n_clusters:
            raise ValueError("Jumlah sampel lebih kecil dari n_clusters.")
        d = len(data[0])
        k = self.n_clusters
        rng = random.Random(self.random_state)
        tol_sq = self.tol * self.tol

        best_inertia = math.inf
        best_centroids: List[Tuple[float, ...]] = []
        best_labels: List[int] = []
        best_iter = 0

        for _ in range(self.n_init):
            centroids = self._init_kmeans_pp(data, rng)
            labels: List[int] = []
            inertia = math.inf
            it = 0

            for it in range(1, self.max_iter + 1):
                labels, sums, counts, inertia = self._assign_step(data, centroids, d)

                max_shift_sq = 0.0
                new_centroids: List[Tuple[float, ...]] = []
                for c_idx in range(k):
                    cnt = counts[c_idx]
                    if cnt == 0:
                        nc = data[rng.randrange(n)]
                    else:
                        inv_cnt = 1.0 / cnt
                        s_row = sums[c_idx]
                        nc = tuple(s_row[j] * inv_cnt for j in range(d))
                    shift_sq = _sq_dist(nc, centroids[c_idx])
                    if shift_sq > max_shift_sq:
                        max_shift_sq = shift_sq
                    new_centroids.append(nc)

                centroids = new_centroids
                if max_shift_sq <= tol_sq:
                    break

            labels, _, _, final_inertia = self._assign_step(data, centroids, d)
            if final_inertia < best_inertia:
                best_inertia = final_inertia
                best_centroids = centroids
                best_labels = labels
                best_iter = it

        self.centroids_ = [list(c) for c in best_centroids]
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_iter
        return self

    def predict_distances(self, X: Sequence[Sequence[float]]) -> List[List[float]]:
        if not self.centroids_:
            raise RuntimeError("Model ScratchKMeans belum dilatih.")
        data = _to_float_tuples(X)
        ctrs = [tuple(c) for c in self.centroids_]
        d = len(ctrs[0])
        sqrt = math.sqrt
        out: List[List[float]] = []

        for row in data:
            row_dists: List[float] = []
            for ctr in ctrs:
                d2 = 0.0
                for j in range(d):
                    diff = row[j] - ctr[j]
                    d2 += diff * diff
                row_dists.append(sqrt(d2))
            out.append(row_dists)
        return out

    def predict(self, X: Sequence[Sequence[float]]) -> List[int]:
        if not self.centroids_:
            raise RuntimeError("Model ScratchKMeans belum dilatih.")
        data = _to_float_tuples(X)
        ctrs = [tuple(c) for c in self.centroids_]
        d = len(ctrs[0])
        labels, _, _, _ = self._assign_step(data, ctrs, d)
        return labels

    def fit_predict(self, X: Sequence[Sequence[float]]) -> List[int]:
        self.fit(X)
        return list(self.labels_)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": "kmeans",
            "n_clusters": self.n_clusters,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "random_state": self.random_state,
            "inertia": self.inertia_,
            "n_iter": self.n_iter_,
            "centroids": [list(c) for c in self.centroids_],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ScratchKMeans":
        obj = cls(
            n_clusters=payload["n_clusters"],
            n_init=payload.get("n_init", 3),
            max_iter=payload.get("max_iter", 50),
            tol=payload.get("tol", 1e-4),
            random_state=payload.get("random_state", 42),
        )
        obj.centroids_ = [[float(v) for v in c] for c in payload["centroids"]]
        obj.inertia_ = float(payload.get("inertia", 0.0))
        obj.n_iter_ = int(payload.get("n_iter", 0))
        return obj


class ScratchDBSCAN:
    """Implementasi manual DBSCAN menggunakan Grid Spatial Hashing berlebar sel `eps / sqrt(d)`.

    Properti geometris kunci: karena diagonal ruang sel kubus berlebar `eps / sqrt(d)` adalah tepat
    `eps`, maka setiap dua titik di dalam sel yang sama PASTI berjarak <= `eps`. Akibatnya:
    - Sel dengan >= `min_samples` titik langsung menjadi core-cell (semua titik di dalamnya core
      points dalam 1 klaster yang sama, tanpa pengecekan pasangan O(m^2) di dalam sel).
    - Hubungan antar sel hanya dicek pada sel tetangga yang eksis dalam radius sel `ceil(sqrt(d))`.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 20) -> None:
        if eps <= 0.0:
            raise ValueError("eps harus > 0.")
        if min_samples < 1:
            raise ValueError("min_samples harus >= 1.")
        self.eps = float(eps)
        self.min_samples = int(min_samples)

        self.labels_: List[int] = []
        self.core_points_: List[Tuple[float, ...]] = []
        self.core_labels_: List[int] = []
        self._core_grid: Dict[Tuple[int, ...], List[int]] = {}
        self._dim: int = 0

    @staticmethod
    def _neighbor_offsets(dim: int, radius_cells: int) -> List[Tuple[int, ...]]:
        offsets: List[Tuple[int, ...]] = [()]
        rng_vals = range(-radius_cells, radius_cells + 1)
        for _ in range(dim):
            offsets = [prefix + (delta,) for prefix in offsets for delta in rng_vals]
        # Saring offset yang jarak minimum antar-selnya masih <= radius_cells (hemat iterasi)
        return offsets

    def fit(self, X: Sequence[Sequence[float]]) -> "ScratchDBSCAN":
        data = _to_float_tuples(X)
        n = len(data)
        if n == 0:
            raise ValueError("Data latih tidak boleh kosong.")
        dim = len(data[0])
        self._dim = dim

        cell_size = self.eps / math.sqrt(dim)
        inv_cell = 1.0 / cell_size
        eps_sq = self.eps * self.eps
        floor = math.floor

        grid: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
        point_cells: List[Tuple[int, ...]] = []
        for i, row in enumerate(data):
            ckey = tuple(floor(v * inv_cell) for v in row)
            point_cells.append(ckey)
            grid[ckey].append(i)

        # Radius pencarian sel tetangga: ceil(sqrt(dim))
        cell_radius = int(math.ceil(math.sqrt(dim)))
        raw_offsets = self._neighbor_offsets(dim, cell_radius)
        # Filter offset: jarak minimum antara dua kubus sel berjarak delta adalah sqrt(sum(max(|d|-1, 0)^2)) * cell_size
        valid_offsets = [
            off
            for off in raw_offsets
            if sum((max(abs(v) - 1, 0) ** 2) for v in off) * (cell_size * cell_size) <= eps_sq + 1e-12
        ]

        # Hitung bounding box setiap sel sekali saja untuk mempercepat pruning Langkah 1, 2, dan 3
        all_cell_bbox: Dict[Tuple[int, ...], Tuple[Tuple[float, ...], Tuple[float, ...]]] = {}
        for ck, idxs in grid.items():
            mins = [math.inf] * dim
            maxs = [-math.inf] * dim
            for idx in idxs:
                pt = data[idx]
                for j in range(dim):
                    v = pt[j]
                    if v < mins[j]:
                        mins[j] = v
                    if v > maxs[j]:
                        maxs[j] = v
            all_cell_bbox[ck] = (tuple(mins), tuple(maxs))

        def _bbox_sq_dist(b1: Tuple[Tuple[float, ...], Tuple[float, ...]], b2: Tuple[Tuple[float, ...], Tuple[float, ...]]) -> float:
            min1, max1 = b1
            min2, max2 = b2
            d2 = 0.0
            for j in range(dim):
                if max1[j] < min2[j]:
                    diff = min2[j] - max1[j]
                    d2 += diff * diff
                elif max2[j] < min1[j]:
                    diff = min1[j] - max2[j]
                    d2 += diff * diff
            return d2

        def _point_bbox_sq_dist(pt: Tuple[float, ...], bbox: Tuple[Tuple[float, ...], Tuple[float, ...]]) -> float:
            mins, maxs = bbox
            d2 = 0.0
            for j in range(dim):
                v = pt[j]
                if v < mins[j]:
                    diff = mins[j] - v
                    d2 += diff * diff
                elif v > maxs[j]:
                    diff = v - maxs[j]
                    d2 += diff * diff
            return d2

        # Precompute daftar sel tetangga yang benar-benar ada di grid DAN bounding box-nya <= eps
        active_cells = list(grid.keys())
        cell_neighbors: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
        for ck in active_cells:
            b_ck = all_cell_bbox[ck]
            nbs: List[Tuple[int, ...]] = []
            for off in valid_offsets:
                cand = tuple(ck[j] + off[j] for j in range(dim))
                if cand in grid and _bbox_sq_dist(b_ck, all_cell_bbox[cand]) <= eps_sq:
                    nbs.append(cand)
            cell_neighbors[ck] = nbs

        # Langkah 1: Tentukan seluruh core points (fast-path untuk dense cell >= min_samples)
        is_core = [False] * n
        for ck, idxs in grid.items():
            if len(idxs) >= self.min_samples:
                for idx in idxs:
                    is_core[idx] = True
            else:
                nb_cells = cell_neighbors[ck]
                if sum(len(grid[nc]) for nc in nb_cells) < self.min_samples:
                    continue
                for idx in idxs:
                    pt = data[idx]
                    cnt = len(idxs)  # semua titik di sel sendiri berjarak <= eps
                    for nc in nb_cells:
                        if nc == ck:
                            continue
                        if _point_bbox_sq_dist(pt, all_cell_bbox[nc]) > eps_sq:
                            continue
                        for other_idx in grid[nc]:
                            if _sq_dist(pt, data[other_idx]) <= eps_sq:
                                cnt += 1
                                if cnt >= self.min_samples:
                                    break
                        if cnt >= self.min_samples:
                            break
                    if cnt >= self.min_samples:
                        is_core[idx] = True

        # Langkah 2: Union-Find (Disjoint Set) pada core points & dense cells
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # Gabungkan semua core point di dalam sel yang sama & gunakan bounding box sel
        cell_core_rep: Dict[Tuple[int, ...], int] = {}
        cell_cores: Dict[Tuple[int, ...], List[int]] = {}
        cell_bbox: Dict[Tuple[int, ...], Tuple[Tuple[float, ...], Tuple[float, ...]]] = {}
        for ck, idxs in grid.items():
            cores = [idx for idx in idxs if is_core[idx]]
            if cores:
                cell_cores[ck] = cores
                rep = cores[0]
                cell_core_rep[ck] = rep
                for c_idx in cores[1:]:
                    union(rep, c_idx)
                cell_bbox[ck] = all_cell_bbox[ck]

        # Gabungkan core points antar sel tetangga dengan bounding-box pruning
        for ck, cores_a in cell_cores.items():
            rep_a = cell_core_rep[ck]
            bbox_a = cell_bbox[ck]
            for nc in cell_neighbors[ck]:
                if nc <= ck or nc not in cell_cores:
                    continue
                rep_b = cell_core_rep[nc]
                if find(rep_a) == find(rep_b):
                    continue
                bbox_b = cell_bbox[nc]
                if _bbox_sq_dist(bbox_a, bbox_b) > eps_sq:
                    continue
                cores_b = cell_cores[nc]
                # Saring kandidat titik di masing-masing sel yang masih dalam radius eps dari bbox lawan
                cand_a = [ia for ia in cores_a if _point_bbox_sq_dist(data[ia], bbox_b) <= eps_sq]
                if not cand_a:
                    continue
                cand_b = [ib for ib in cores_b if _point_bbox_sq_dist(data[ib], bbox_a) <= eps_sq]
                if not cand_b:
                    continue
                connected = False
                for ia in cand_a:
                    pa = data[ia]
                    for ib in cand_b:
                        if _sq_dist(pa, data[ib]) <= eps_sq:
                            union(rep_a, rep_b)
                            connected = True
                            break
                    if connected:
                        break

        # Tetapkan label klaster ke core points
        labels = [-1] * n
        root_to_cid: Dict[int, int] = {}
        next_cid = 0
        for i in range(n):
            if is_core[i]:
                r = find(i)
                cid = root_to_cid.get(r)
                if cid is None:
                    cid = next_cid
                    root_to_cid[r] = cid
                    next_cid += 1
                labels[i] = cid

        # Langkah 3: Tetapkan border points (non-core yang berada <= eps dari core point)
        for i in range(n):
            if is_core[i]:
                continue
            ck = point_cells[i]
            pt = data[i]
            assigned = -1
            for nc in cell_neighbors[ck]:
                cores_b = cell_cores.get(nc)
                if not cores_b or _point_bbox_sq_dist(pt, cell_bbox[nc]) > eps_sq:
                    continue
                for ib in cores_b:
                    if _sq_dist(pt, data[ib]) <= eps_sq:
                        assigned = labels[ib]
                        break
                if assigned != -1:
                    break
            labels[i] = assigned

        self.labels_ = labels

        # Simpan core points terkompresi (maks 25 titik per sub-sel eps/sqrt(d)) untuk predict() super cepat
        self.core_points_ = []
        self.core_labels_ = []
        self._core_grid = defaultdict(list)
        inv_eps = 1.0 / self.eps
        for ck, cores in cell_cores.items():
            # Ambil paling banyak 12 titik merata per sel core (sel sudah berdiameter <= eps)
            step = max(1, len(cores) // 12)
            for idx in cores[::step][:12]:
                c_pos = len(self.core_points_)
                pt = data[idx]
                self.core_points_.append(pt)
                self.core_labels_.append(labels[idx])
                self._core_grid[tuple(floor(v * inv_eps) for v in pt)].append(c_pos)

        return self

    def predict(self, X: Sequence[Sequence[float]]) -> List[int]:
        """Memprediksi label data baru berdasarkan core point terdekat dalam radius `eps`."""
        data = _to_float_tuples(X)
        if not self.core_points_:
            return [-1] * len(data)

        inv_eps = 1.0 / self.eps
        eps_sq = self.eps * self.eps
        floor = math.floor
        offsets = self._neighbor_offsets(self._dim, 1)
        out_labels: List[int] = []

        for row in data:
            base = tuple(floor(v * inv_eps) for v in row)
            best_d2 = eps_sq
            best_label = -1
            for off in offsets:
                cell = tuple(base[j] + off[j] for j in range(self._dim))
                bucket = self._core_grid.get(cell)
                if not bucket:
                    continue
                for c_idx in bucket:
                    d2 = _sq_dist(row, self.core_points_[c_idx])
                    if d2 <= best_d2:
                        best_d2 = d2
                        best_label = self.core_labels_[c_idx]
                        if d2 <= 1e-9:
                            break
            out_labels.append(best_label)
        return out_labels

    def fit_predict(self, X: Sequence[Sequence[float]]) -> List[int]:
        self.fit(X)
        return list(self.labels_)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": "dbscan",
            "eps": self.eps,
            "min_samples": self.min_samples,
            "dim": self._dim,
            "core_points": [list(p) for p in self.core_points_],
            "core_labels": list(self.core_labels_),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ScratchDBSCAN":
        obj = cls(eps=payload["eps"], min_samples=payload["min_samples"])
        obj._dim = int(payload["dim"])
        obj.core_points_ = [tuple(float(v) for v in p) for p in payload.get("core_points", [])]
        obj.core_labels_ = [int(v) for v in payload.get("core_labels", [])]
        inv_eps = 1.0 / obj.eps
        floor = math.floor
        obj._core_grid = defaultdict(list)
        for idx, pt in enumerate(obj.core_points_):
            obj._core_grid[tuple(floor(v * inv_eps) for v in pt)].append(idx)
        return obj


class ScratchGMM:
    """Implementasi manual Gaussian Mixture Model (Diagonal Covariance, EM) dalam Pure Python."""

    def __init__(
        self,
        n_components: int = 5,
        max_iter: int = 45,
        tol: float = 1e-3,
        reg_covar: float = 1e-4,
        n_init: int = 2,
        random_state: int = 42,
    ) -> None:
        if n_components < 1:
            raise ValueError("n_components harus >= 1.")
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg_covar = float(reg_covar)
        self.n_init = int(n_init)
        self.random_state = int(random_state)

        self.weights_: List[float] = []
        self.means_: List[List[float]] = []
        self.variances_: List[List[float]] = []
        self.log_likelihood_: float = -math.inf
        self.n_iter_: int = 0
        self.labels_: List[int] = []

    @staticmethod
    def _precompute_component_terms(
        weights: Sequence[float],
        variances: Sequence[Sequence[float]],
        dim: int,
    ) -> Tuple[List[Tuple[float, ...]], List[float]]:
        log_2pi_d = dim * math.log(2.0 * math.pi)
        inv_vars: List[Tuple[float, ...]] = []
        log_consts: List[float] = []
        for k_idx, var_k in enumerate(variances):
            iv_k = tuple(1.0 / v for v in var_k)
            log_det = sum(math.log(v) for v in var_k)
            w = weights[k_idx] if weights[k_idx] > 1e-15 else 1e-15
            inv_vars.append(iv_k)
            log_consts.append(math.log(w) - 0.5 * (log_2pi_d + log_det))
        return inv_vars, log_consts

    def fit(self, X: Sequence[Sequence[float]]) -> "ScratchGMM":
        data = _to_float_tuples(X)
        n = len(data)
        if n < self.n_components:
            raise ValueError("Jumlah sampel lebih kecil dari n_components.")
        d = len(data[0])
        k = self.n_components
        exp = math.exp
        log = math.log
        neg_inf = -math.inf

        best_ll = neg_inf
        best_weights: List[float] = []
        best_means: List[List[float]] = []
        best_vars: List[List[float]] = []
        best_iter = 0

        for init_idx in range(self.n_init):
            km = ScratchKMeans(
                n_clusters=k,
                n_init=1,
                max_iter=15,
                tol=1e-3,
                random_state=self.random_state + init_idx * 17,
            ).fit(data)

            means = [tuple(c) for c in km.centroids_]
            counts = [0] * k
            for lbl in km.labels_:
                counts[lbl] += 1

            weights = [max(cnt / n, 1e-6) for cnt in counts]
            w_sum = sum(weights)
            weights = [w / w_sum for w in weights]

            variances_list = [[0.0] * d for _ in range(k)]
            for i, row in enumerate(data):
                c = km.labels_[i]
                mu = means[c]
                v_row = variances_list[c]
                for j in range(d):
                    diff = row[j] - mu[j]
                    v_row[j] += diff * diff
            variances = [
                [(variances_list[c][j] / max(counts[c], 1)) + self.reg_covar for j in range(d)]
                for c in range(k)
            ]

            prev_ll = neg_inf
            total_ll = neg_inf
            it = 0

            for it in range(1, self.max_iter + 1):
                inv_vars, log_consts = self._precompute_component_terms(weights, variances, d)

                nk = [0.0] * k
                weighted_x = [[0.0] * d for _ in range(k)]
                weighted_x2 = [[0.0] * d for _ in range(k)]
                total_ll = 0.0

                for row in data:
                    log_probs = [0.0] * k
                    max_lp = neg_inf
                    for c in range(k):
                        mu = means[c]
                        iv = inv_vars[c]
                        mahal = 0.0
                        for j in range(d):
                            diff = row[j] - mu[j]
                            mahal += diff * diff * iv[j]
                        lp = log_consts[c] - 0.5 * mahal
                        log_probs[c] = lp
                        if lp > max_lp:
                            max_lp = lp

                    sum_exp = 0.0
                    exps = [0.0] * k
                    for c in range(k):
                        val = exp(log_probs[c] - max_lp)
                        exps[c] = val
                        sum_exp += val

                    total_ll += max_lp + log(sum_exp)
                    inv_sum = 1.0 / sum_exp

                    for c in range(k):
                        resp = exps[c] * inv_sum
                        if resp < 1e-12:
                            continue
                        nk[c] += resp
                        wx = weighted_x[c]
                        wx2 = weighted_x2[c]
                        for j in range(d):
                            xv = row[j]
                            wx[j] += resp * xv
                            wx2[j] += resp * xv * xv

                new_means: List[Tuple[float, ...]] = []
                for c in range(k):
                    eff_n = nk[c]
                    if eff_n < 1e-6:
                        weights[c] = 1e-6
                        new_means.append(means[c])
                        variances[c] = [1.0 + self.reg_covar] * d
                        continue
                    weights[c] = eff_n / n
                    inv_nk = 1.0 / eff_n
                    mu_c = tuple(weighted_x[c][j] * inv_nk for j in range(d))
                    var_c = [
                        max((weighted_x2[c][j] * inv_nk) - (mu_c[j] * mu_c[j]), 0.0) + self.reg_covar
                        for j in range(d)
                    ]
                    new_means.append(mu_c)
                    variances[c] = var_c

                means = new_means
                w_total = sum(weights)
                weights = [w / w_total for w in weights]

                if abs(total_ll - prev_ll) / n < self.tol:
                    break
                prev_ll = total_ll

            if total_ll > best_ll:
                best_ll = total_ll
                best_weights = weights
                best_means = [list(m) for m in means]
                best_vars = variances
                best_iter = it

        self.weights_ = best_weights
        self.means_ = best_means
        self.variances_ = best_vars
        self.log_likelihood_ = best_ll
        self.n_iter_ = best_iter
        self.labels_ = self.predict(data)
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> List[List[float]]:
        if not self.means_:
            raise RuntimeError("Model ScratchGMM belum dilatih.")
        data = _to_float_tuples(X)
        k = len(self.means_)
        d = len(self.means_[0])
        means_t = [tuple(m) for m in self.means_]
        inv_vars, log_consts = self._precompute_component_terms(self.weights_, self.variances_, d)
        exp = math.exp
        neg_inf = -math.inf

        probs: List[List[float]] = []
        for row in data:
            log_p = [0.0] * k
            max_lp = neg_inf
            for c in range(k):
                mu = means_t[c]
                iv = inv_vars[c]
                mahal = 0.0
                for j in range(d):
                    diff = row[j] - mu[j]
                    mahal += diff * diff * iv[j]
                lp = log_consts[c] - 0.5 * mahal
                log_p[c] = lp
                if lp > max_lp:
                    max_lp = lp
            exps = [exp(lp - max_lp) for lp in log_p]
            s = sum(exps)
            probs.append([e / s for e in exps])
        return probs

    def predict(self, X: Sequence[Sequence[float]]) -> List[int]:
        probs = self.predict_proba(X)
        return [max(range(len(p)), key=p.__getitem__) for p in probs]

    def fit_predict(self, X: Sequence[Sequence[float]]) -> List[int]:
        self.fit(X)
        return list(self.labels_)

    def score_samples_total_ll(self, X: Sequence[Sequence[float]]) -> float:
        data = _to_float_tuples(X)
        k = len(self.means_)
        d = len(self.means_[0])
        means_t = [tuple(m) for m in self.means_]
        inv_vars, log_consts = self._precompute_component_terms(self.weights_, self.variances_, d)
        exp = math.exp
        log = math.log
        neg_inf = -math.inf

        total = 0.0
        for row in data:
            log_p = [0.0] * k
            max_lp = neg_inf
            for c in range(k):
                mu = means_t[c]
                iv = inv_vars[c]
                mahal = 0.0
                for j in range(d):
                    diff = row[j] - mu[j]
                    mahal += diff * diff * iv[j]
                lp = log_consts[c] - 0.5 * mahal
                log_p[c] = lp
                if lp > max_lp:
                    max_lp = lp
            total += max_lp + log(sum(exp(lp - max_lp) for lp in log_p))
        return total

    def _n_parameters(self) -> int:
        d = len(self.means_[0])
        k = self.n_components
        return k * d + k * d + (k - 1)

    def bic(self, X: Sequence[Sequence[float]]) -> float:
        return -2.0 * self.score_samples_total_ll(X) + self._n_parameters() * math.log(len(X))

    def aic(self, X: Sequence[Sequence[float]]) -> float:
        return -2.0 * self.score_samples_total_ll(X) + 2.0 * self._n_parameters()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": "gmm",
            "n_components": self.n_components,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "reg_covar": self.reg_covar,
            "n_init": self.n_init,
            "random_state": self.random_state,
            "log_likelihood": self.log_likelihood_,
            "n_iter": self.n_iter_,
            "weights": list(self.weights_),
            "means": [list(m) for m in self.means_],
            "variances": [list(v) for v in self.variances_],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ScratchGMM":
        obj = cls(
            n_components=payload["n_components"],
            max_iter=payload.get("max_iter", 45),
            tol=payload.get("tol", 1e-3),
            reg_covar=payload.get("reg_covar", 1e-4),
            n_init=payload.get("n_init", 2),
            random_state=payload.get("random_state", 42),
        )
        obj.weights_ = [float(w) for w in payload["weights"]]
        obj.means_ = [[float(v) for v in m] for m in payload["means"]]
        obj.variances_ = [[float(v) for v in var] for var in payload["variances"]]
        obj.log_likelihood_ = float(payload.get("log_likelihood", 0.0))
        obj.n_iter_ = int(payload.get("n_iter", 0))
        return obj


def load_scratch_model_from_dict(payload: Dict[str, Any]) -> Any:
    """Memuat model clustering manual (KMeans/DBSCAN/GMM) dari dictionary JSON."""
    algo = str(payload.get("algorithm", "")).lower()
    if algo == "kmeans":
        return ScratchKMeans.from_dict(payload)
    if algo == "gmm":
        return ScratchGMM.from_dict(payload)
    if algo == "dbscan":
        return ScratchDBSCAN.from_dict(payload)
    raise ValueError(f"Algoritma model tidak dikenali pada artefak: {algo!r}")


def save_champion_artifact(artifact_dict: Dict[str, Any], path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(artifact_dict, indent=2, ensure_ascii=False), encoding="utf-8")


def load_champion_artifact(path: Path | str) -> Dict[str, Any]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Artefak Champion Model tidak ditemukan di {target.resolve()}.")
    return json.loads(target.read_text(encoding="utf-8"))
