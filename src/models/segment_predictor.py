"""Engine inferensi Champion Model hasil pelatihan CRISP-DM (Pure Python Manual Algorithms).

Modul ini memuat artefak eksak `data/champion_model_artifact.json` yang diekspor dari
`notebook/olist_customer_segmentation_crisp_dm.ipynb` dan menjalankan inferensi menggunakan
`ScratchPreprocessor` serta model manual (`ScratchKMeans`, `ScratchGMM`, atau `ScratchDBSCAN`)
dari `src/models/scratch_clustering.py`.

Dengan demikian, prediksi pelanggan tunggal maupun batch pada Dashboard dijamin 100% identik
dengan pipeline preprocessing dan parameter model terbaik hasil pelatihan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.models.scratch_clustering import (
    ScratchDBSCAN,
    ScratchGMM,
    ScratchKMeans,
    ScratchPreprocessor,
    load_champion_artifact,
    load_scratch_model_from_dict,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEGMENTS_CSV = PROJECT_ROOT / "data" / "olist_customer_segments.csv"
DEFAULT_MODEL_ARTIFACT_JSON = PROJECT_ROOT / "data" / "champion_model_artifact.json"
DEFAULT_BENCHMARK_JSON = PROJECT_ROOT / "data" / "model_benchmark_results.json"

# Aturan validasi domain untuk seluruh fitur kandidat yang mungkin dipilih Champion Model.
INPUT_CONSTRAINTS: Dict[str, Dict[str, Any]] = {
    "recency": {
        "label": "Hari sejak transaksi terakhir (Recency)",
        "min": 0.0,
        "max": None,
        "exclusive_min": False,
        "default": 60.0,
        "step": 5.0,
        "ui_min": 1.0,
        "ui_max": 700.0,
    },
    "frequency": {
        "label": "Jumlah transaksi (Frequency)",
        "min": 1.0,
        "max": None,
        "exclusive_min": False,
        "default": 1.0,
        "step": 1.0,
        "ui_min": 1.0,
        "ui_max": 20.0,
    },
    "monetary": {
        "label": "Total nilai belanja (R$)",
        "min": 0.0,
        "max": None,
        "exclusive_min": True,  # strictly > 0
        "default": 280.0,
        "step": 10.0,
        "ui_min": 10.0,
        "ui_max": 15000.0,
    },
    "avg_basket_size": {
        "label": "Rata-rata jumlah barang per pesanan",
        "min": 1.0,
        "max": None,
        "exclusive_min": False,
        "default": 2.0,
        "step": 0.5,
        "ui_min": 1.0,
        "ui_max": 15.0,
    },
    "avg_review_score": {
        "label": "Rating kepuasan pelanggan (1,0 sampai 5,0)",
        "min": 1.0,
        "max": 5.0,
        "exclusive_min": False,
        "default": 4.5,
        "step": 0.1,
        "ui_min": 1.0,
        "ui_max": 5.0,
    },
    "avg_freight_ratio": {
        "label": "Rasio ongkir terhadap total pesanan (0,0 - 1,0)",
        "min": 0.0,
        "max": 1.0,
        "exclusive_min": False,
        "default": 0.18,
        "step": 0.02,
        "ui_min": 0.0,
        "ui_max": 1.0,
    },
    "avg_installments": {
        "label": "Rata-rata jumlah cicilan pembayaran",
        "min": 1.0,
        "max": None,
        "exclusive_min": False,
        "default": 3.0,
        "step": 1.0,
        "ui_min": 1.0,
        "ui_max": 24.0,
    },
}

STANDARD_OUTPUT_COLS: List[str] = [
    "predicted_cluster",
    "segment_persona",
    "strategic_objective",
    "recommended_action",
    "euclidean_distance",
    "relative_affinity_pct",
]


@dataclass
class SegmentPredictorArtifact:
    """Menyimpan Champion Model manual terlatih, preprocessor, fitur aktif, dan metadata persona."""

    model_display_name: str
    algorithm: str
    feature_space_label: str
    feature_cols: List[str]
    preprocessor: ScratchPreprocessor
    model: Any
    cluster_ids: List[int]
    cluster_meta: Dict[int, Dict[str, Any]]
    segment_profiles: pd.DataFrame
    full_metrics: Dict[str, Any]
    test_metrics: Dict[str, Any]
    artifact_source: str = "champion_model_artifact.json"


def build_predictor_artifact(
    model_artifact_json: Path | str = DEFAULT_MODEL_ARTIFACT_JSON,
) -> SegmentPredictorArtifact:
    """Memuat Champion Model eksak dari `data/champion_model_artifact.json`."""
    artifact_path = Path(model_artifact_json)
    saved = load_champion_artifact(artifact_path)

    preprocessor = ScratchPreprocessor.from_dict(saved["preprocessor"])
    model = load_scratch_model_from_dict(saved["model"])
    feature_cols = list(saved["feature_cols"])
    cluster_ids = [int(cid) for cid in saved["cluster_ids"]]
    cluster_meta = {int(k): v for k, v in saved["cluster_meta"].items()}
    segment_profiles = (
        pd.DataFrame(saved["segment_profiles"])
        .sort_values("segment_persona")
        .reset_index(drop=True)
    )

    return SegmentPredictorArtifact(
        model_display_name=str(saved.get("model_display_name", f"{saved['algorithm'].upper()} Champion")),
        algorithm=str(saved["algorithm"]).lower(),
        feature_space_label=str(saved.get("feature_space_label", "")),
        feature_cols=feature_cols,
        preprocessor=preprocessor,
        model=model,
        cluster_ids=cluster_ids,
        cluster_meta=cluster_meta,
        segment_profiles=segment_profiles,
        full_metrics=dict(saved.get("full_metrics", {})),
        test_metrics=dict(saved.get("test_metrics", {})),
        artifact_source=artifact_path.name,
    )


def validate_inference_inputs(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> List[List[float]]:
    """Memvalidasi kolom fitur wajib sesuai Champion Model dan mengembalikan matrix list[list[float]]."""
    if df.empty:
        raise ValueError("Data input tidak memiliki baris pelanggan untuk diprediksi.")

    missing = [col for col in feature_cols if col not in df.columns]
    if missing:
        raise ValueError("Kolom wajib belum lengkap: " + ", ".join(missing))

    col_values: Dict[str, List[float]] = {}
    for col in feature_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.isna().any():
            raise ValueError(f"Kolom '{col}' mengandung nilai kosong atau bukan angka.")
        vals = [float(v) for v in series.tolist()]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"Kolom '{col}' mengandung nilai tidak berhingga (inf).")

        rules = INPUT_CONSTRAINTS.get(col)
        if rules:
            min_val = rules["min"]
            max_val = rules["max"]
            exclusive_min = bool(rules["exclusive_min"])
            if min_val is not None:
                if exclusive_min and any(v <= min_val for v in vals):
                    raise ValueError(f"Kolom '{col}' harus lebih besar dari {min_val:g}.")
                if not exclusive_min and any(v < min_val for v in vals):
                    raise ValueError(f"Kolom '{col}' tidak boleh kurang dari {min_val:g}.")
            if max_val is not None and any(v > max_val for v in vals):
                raise ValueError(f"Kolom '{col}' tidak boleh lebih besar dari {max_val:g}.")
        col_values[col] = vals

    n_rows = len(df)
    return [[col_values[col][i] for col in feature_cols] for i in range(n_rows)]


def _score_rows(
    df: pd.DataFrame,
    artifact: SegmentPredictorArtifact,
) -> tuple[List[List[float]], List[List[float]], List[List[float]], List[int]]:
    """Menjalankan preprocessing + prediksi menggunakan Champion Model manual (Scratch)."""
    raw_rows = validate_inference_inputs(df, artifact.feature_cols)
    scaled_rows = artifact.preprocessor.transform(raw_rows)
    model = artifact.model

    if isinstance(model, ScratchKMeans):
        dists = model.predict_distances(scaled_rows)
        affinities: List[List[float]] = []
        best_cids: List[int] = []
        for row_d in dists:
            inv = [1.0 / (d + 1e-6) for d in row_d]
            s_inv = sum(inv)
            affinities.append([(v / s_inv) * 100.0 for v in inv])
            best_idx = min(range(len(row_d)), key=lambda idx: row_d[idx])
            best_cids.append(artifact.cluster_ids[best_idx])
        return scaled_rows, dists, affinities, best_cids

    if isinstance(model, ScratchGMM):
        probs = model.predict_proba(scaled_rows)
        affinities = [[p * 100.0 for p in p_row] for p_row in probs]
        # Hitung jarak Euclidean ke mean tiap komponen sebagai referensi
        dists = []
        for row in scaled_rows:
            row_d = [
                math.sqrt(sum((a - b) ** 2 for a, b in zip(row, mu)))
                for mu in model.means_
            ]
            dists.append(row_d)
        best_cids = [
            artifact.cluster_ids[max(range(len(p_row)), key=lambda idx: p_row[idx])]
            for p_row in probs
        ]
        return scaled_rows, dists, affinities, best_cids

    if isinstance(model, ScratchDBSCAN):
        preds = model.predict(scaled_rows)
        n_cl = len(artifact.cluster_ids)
        dists = [[0.0] * n_cl for _ in scaled_rows]
        affinities = [[0.0] * n_cl for _ in scaled_rows]
        for i, cid in enumerate(preds):
            if cid in artifact.cluster_ids:
                idx = artifact.cluster_ids.index(cid)
                affinities[i][idx] = 100.0
        return scaled_rows, dists, affinities, preds

    raise TypeError(f"Tipe model tidak didukung untuk inferensi: {type(model).__name__}")


def predict_single_customer(
    features: Dict[str, float],
    artifact: SegmentPredictorArtifact,
) -> Dict[str, Any]:
    """Memprediksi segmen satu pelanggan baru menggunakan Champion Model manual."""
    row_df = pd.DataFrame([{col: float(features[col]) for col in artifact.feature_cols}])
    scaled_rows, dists_mat, affinity_mat, best_cids = _score_rows(row_df, artifact)

    vec = scaled_rows[0]
    dists = dists_mat[0]
    affs = affinity_mat[0]
    best_cid = int(best_cids[0])
    best_pos = artifact.cluster_ids.index(best_cid)

    distance_rows = []
    for idx, cid in enumerate(artifact.cluster_ids):
        meta = artifact.cluster_meta[cid]
        distance_rows.append(
            {
                "cluster_id": cid,
                "segment_persona": meta["segment_persona"],
                "euclidean_distance": round(float(dists[idx]), 4),
                "relative_affinity_pct": round(float(affs[idx]), 1),
            }
        )
    distance_df = (
        pd.DataFrame(distance_rows)
        .sort_values("relative_affinity_pct", ascending=False)
        .reset_index(drop=True)
    )

    return {
        **artifact.cluster_meta[best_cid],
        "predicted_cluster": best_cid,
        "euclidean_distance": round(float(dists[best_pos]), 4),
        "relative_affinity_pct": round(float(affs[best_pos]), 1),
        "distances": distance_df,
        "input_values": {col: float(features[col]) for col in artifact.feature_cols},
        "scaled_values": {
            col: round(float(vec[idx]), 4) for idx, col in enumerate(artifact.feature_cols)
        },
    }


def predict_batch_customers(
    df: pd.DataFrame,
    artifact: SegmentPredictorArtifact,
) -> pd.DataFrame:
    """Memprediksi segmen untuk sekumpulan pelanggan baru dari DataFrame/CSV."""
    _, dists, affinities, pred_clusters = _score_rows(df, artifact)

    out = df.copy().reset_index(drop=True)
    if "customer_ref" not in out.columns:
        if "customer_unique_id" in out.columns:
            out["customer_ref"] = out["customer_unique_id"].astype(str)
        else:
            out["customer_ref"] = [f"CUST-{i + 1:04d}" for i in range(len(out))]

    cid_to_pos = {cid: idx for idx, cid in enumerate(artifact.cluster_ids)}
    out["predicted_cluster"] = pred_clusters
    out["segment_persona"] = [artifact.cluster_meta[c]["segment_persona"] for c in pred_clusters]
    out["strategic_objective"] = [artifact.cluster_meta[c]["strategic_objective"] for c in pred_clusters]
    out["recommended_action"] = [artifact.cluster_meta[c]["recommended_action"] for c in pred_clusters]
    out["euclidean_distance"] = [
        round(float(dists[i][cid_to_pos[c]]), 4) for i, c in enumerate(pred_clusters)
    ]
    out["relative_affinity_pct"] = [
        round(float(affinities[i][cid_to_pos[c]]), 1) for i, c in enumerate(pred_clusters)
    ]
    return out
