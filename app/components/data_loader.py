"""Lapisan pemuat data ter-cache untuk Data Warehouse SQLite, OLAP, dan model prediksi."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from src.models.segment_predictor import (
    DEFAULT_BENCHMARK_JSON,
    DEFAULT_MODEL_ARTIFACT_JSON,
    SegmentPredictorArtifact,
    build_predictor_artifact,
)
from src.olap.queries import (
    DEFAULT_DB_PATH,
    get_customers_by_segment,
    get_dw_table_summary,
    get_etl_audit_history,
    get_executive_kpis,
    get_filter_options,
    get_kpi_quarter_comparison,
    get_segment_performance_matrix,
    olap_dice_sales,
    olap_drilldown_delivery_service,
    olap_pivot_revenue_segment_by_month,
    olap_rollup_geography,
    olap_rollup_time,
    olap_slice_by_segment,
)


def is_dw_ready(db_path: Path | str = DEFAULT_DB_PATH) -> bool:
    return Path(db_path).exists()


@st.cache_data(show_spinner=False)
def load_executive_kpis() -> Dict[str, float]:
    return get_executive_kpis()


@st.cache_data(show_spinner=False)
def load_quarter_comparison() -> Dict[str, Any]:
    return get_kpi_quarter_comparison()


@st.cache_data(show_spinner=False)
def load_filter_options() -> Dict[str, List[Any]]:
    return get_filter_options()


@st.cache_data(show_spinner=False)
def load_rollup_time(level: str) -> pd.DataFrame:
    return olap_rollup_time(level=level)


@st.cache_data(show_spinner=False)
def load_rollup_geography(level: str, limit: int = 15) -> pd.DataFrame:
    return olap_rollup_geography(level=level, limit=limit)


@st.cache_data(show_spinner=False)
def load_drilldown_delivery(
    year_month: Optional[str] = None,
    region: Optional[str] = None,
) -> pd.DataFrame:
    return olap_drilldown_delivery_service(year_month=year_month, region=region)


@st.cache_data(show_spinner=False)
def load_slice_by_segment(segment_persona: str, top_n: int = 10) -> pd.DataFrame:
    return olap_slice_by_segment(segment_persona=segment_persona, top_n_categories=top_n)


@st.cache_data(show_spinner=False)
def load_dice_sales(
    years: Optional[Tuple[int, ...]] = None,
    regions: Optional[Tuple[str, ...]] = None,
    segments: Optional[Tuple[str, ...]] = None,
    payment_types: Optional[Tuple[str, ...]] = None,
) -> pd.DataFrame:
    return olap_dice_sales(
        years=list(years) if years else None,
        regions=list(regions) if regions else None,
        segments=list(segments) if segments else None,
        payment_types=list(payment_types) if payment_types else None,
    )


@st.cache_data(show_spinner=False)
def load_pivot_revenue_month() -> pd.DataFrame:
    return olap_pivot_revenue_segment_by_month()


@st.cache_data(show_spinner=False)
def load_segment_matrix() -> pd.DataFrame:
    return get_segment_performance_matrix()


@st.cache_data(show_spinner=False)
def load_dw_table_summary() -> pd.DataFrame:
    return get_dw_table_summary()


@st.cache_data(show_spinner=False)
def load_etl_history(limit: int = 15) -> pd.DataFrame:
    return get_etl_audit_history(limit=limit)


@st.cache_data(show_spinner=False)
def load_customers_by_segment(segment_persona: str, limit: int = 500) -> pd.DataFrame:
    return get_customers_by_segment(segment_persona=segment_persona, limit=limit)


@st.cache_resource(show_spinner=False)
def _load_predictor_artifact_cached(_schema_version: str = "v3_scratch_champion") -> SegmentPredictorArtifact:
    return build_predictor_artifact(DEFAULT_MODEL_ARTIFACT_JSON)


def load_predictor_artifact() -> SegmentPredictorArtifact:
    artifact = _load_predictor_artifact_cached()
    if not hasattr(artifact, "model") or not hasattr(artifact, "feature_cols"):
        _load_predictor_artifact_cached.clear()
        artifact = _load_predictor_artifact_cached()
    return artifact


@st.cache_data(show_spinner=False)
def load_model_benchmark(path: Path | str = DEFAULT_BENCHMARK_JSON) -> Dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))
