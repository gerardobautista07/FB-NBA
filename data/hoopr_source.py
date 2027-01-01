from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_hoopr_pbp(path: Path) -> pd.DataFrame:
    """Carga un export histórico de hoopR (Parquet o CSV)."""
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de hoopR: {path}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Formato no soportado para hoopR: {path.suffix}")


def filter_q1_events(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra solo eventos del primer cuarto para acelerar el parseo de First Basket."""
    period_col = next((c for c in ("period_number", "period", "qtr") if c in df.columns), None)
    if period_col is None:
        return df.copy()
    return df[df[period_col] == 1].copy()
