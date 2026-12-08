"""Kaydedilmiş modellerle tek saatlik canlı tahmin ve arayüz için karşılaştırma tablosu.

Öznitelikler eğitimdeki saf fonksiyonla (``build_features``) üretilir: veritabanındaki
geçmişe hedef saat satırı eklenir ve son satır(lar) modele verilir. Böylece eğitim ve
çıkarım arasında öznitelik tutarsızlığı oluşmaz.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import XGBRegressor

from src.config import MODELS_DIR, MW_TO_KW, PROJECT_ROOT, settings
from src.db import database as db
from src.features.engineering import TARGET_COLUMN, WEATHER_FEATURES, build_features
from src.models.arima_model import build_filtered_results
from src.models.metrics import apply_physical_constraints, evaluate_forecast
from src.models.rnn_models import RecurrentForecaster

HISTORY_HOURS = 14 * 24  # SARIMAX filtresi ve gecikme/pencere öznitelikleri için yeterli geçmiş
MODEL_ORDER = ("XGBoost", "GRU", "LSTM", "SARIMAX")
HOUR = pd.Timedelta(hours=1)


# --------------------------------------------------------------------------- #
# Model yükleme
# --------------------------------------------------------------------------- #
@dataclass
class LoadedModel:
    name: str
    kind: str  # xgboost | rnn | sarimax
    model: Any
    feature_names: list[str]
    run_id: int | None = None
    scaler: Any = None
    window: int | None = None


def load_manifest(plant_code: str) -> dict[str, Any]:
    path = MODELS_DIR / plant_code / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} bulunamadı. Önce 'python -m src.models.train_all --plant {plant_code}' çalıştırın.")
    return json.loads(path.read_text(encoding="utf-8"))


def available_models(plant_code: str) -> list[str]:
    try:
        models = load_manifest(plant_code)["models"]
    except FileNotFoundError:
        return []
    return [name for name in MODEL_ORDER if name in models]


def load_model(plant_code: str, model_name: str) -> LoadedModel:
    entry = load_manifest(plant_code)["models"][model_name]
    path = PROJECT_ROOT / entry["artifact_path"]
    run_id = entry.get("run_id")
    if model_name == "XGBoost":
        model = XGBRegressor()
        model.load_model(path)
        return LoadedModel(model_name, "xgboost", model, entry["feature_names"], run_id)
    if model_name in ("LSTM", "GRU"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        network = RecurrentForecaster(config["cell"], checkpoint["n_features"], config["hidden_size"],
                                      config["num_layers"], config["dropout"])
        network.load_state_dict(checkpoint["state_dict"])
        network.eval()
        scaler = joblib.load(PROJECT_ROOT / entry["scaler_path"])
        return LoadedModel(model_name, "rnn", network, scaler["feature_names"], run_id, scaler["scaler"],
                           scaler["window"])
    if model_name == "SARIMAX":
        checkpoint = joblib.load(path)
        return LoadedModel(model_name, "sarimax", checkpoint, checkpoint["exog_columns"], run_id)
    raise ValueError(f"Bilinmeyen model: {model_name}")


# --------------------------------------------------------------------------- #
# Geçmiş veri ve canlı tahmin
# --------------------------------------------------------------------------- #
@dataclass
class HistoryContext:
    """Hedef saatten hemen önceki ``HISTORY_HOURS`` saatlik geçmiş ve varsayılan girdiler."""

    frame: pd.DataFrame
    default_weather: dict[str, float]
    actual_kw: float | None
    is_future: bool
    reference_ts: pd.Timestamp | None


def data_bounds(plant_id: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    row = db.fetch_one(
        "SELECT MIN(ts) AS first_ts, MAX(ts) AS last_ts FROM v_training_dataset WHERE plant_id = :pid",
        {"pid": int(plant_id)},
    )
    if not row or row["first_ts"] is None:
        raise LookupError("Bu santral için veritabanında veri yok.")
    tz = settings.app_timezone
    return pd.Timestamp(row["first_ts"]).tz_convert(tz), pd.Timestamp(row["last_ts"]).tz_convert(tz)


def _hourly_frame(plant_id: int, start: pd.Timestamp, end_inclusive: pd.Timestamp) -> pd.DataFrame:
    frame = db.load_training_frame(plant_id, start.to_pydatetime(), (end_inclusive + HOUR).to_pydatetime())
    frame = frame.drop(columns=["plant_id"]).set_index("ts").sort_index()
    return frame.reindex(pd.date_range(start, end_inclusive, freq="h", name="ts"))


def load_history(plant_id: int, target_ts: pd.Timestamp, hours: int = HISTORY_HOURS) -> HistoryContext:
    """Hedef saat veri aralığındaysa gerçek geçmişi; ileri bir tarihse aynı saat dilimine ait
    en güncel geçmişi (zaman damgaları hedefe kaydırılarak) döndürür."""
    first_ts, last_ts = data_bounds(plant_id)
    target_ts = pd.Timestamp(target_ts).tz_convert(last_ts.tz)
    if target_ts <= last_ts:
        history_end, reference_ts = target_ts - HOUR, None
        weather_ts, is_future = target_ts, False
    else:
        # Verinin bittiği yere en yakın, (hedef − 1 saat) ile aynı yerel saatte biten geçmiş
        anchor = last_ts - HOUR
        needed_hour = (target_ts - HOUR).hour
        history_end = anchor - pd.Timedelta(hours=(anchor.hour - needed_hour) % 24)
        reference_ts, weather_ts, is_future = history_end, history_end + HOUR, True
    history_start = history_end - pd.Timedelta(hours=hours - 1)
    if history_start < first_ts:
        raise ValueError(f"Bu saat için yeterli geçmiş yok: en erken {first_ts + pd.Timedelta(hours=hours):%d.%m.%Y %H:%M}.")

    history = _hourly_frame(plant_id, history_start, history_end)
    if history[TARGET_COLUMN].isna().any():
        raise ValueError("Seçilen saatten önceki geçmişte eksik üretim kaydı var.")
    if is_future:
        history.index = history.index + ((target_ts - HOUR) - history_end)

    current = _hourly_frame(plant_id, weather_ts, weather_ts).iloc[0]
    defaults = {c: float(current[c]) if pd.notna(current[c]) else 0.0 for c in WEATHER_FEATURES}
    actual = None if is_future or pd.isna(current[TARGET_COLUMN]) else float(current[TARGET_COLUMN])
    return HistoryContext(history, defaults, actual, is_future, reference_ts)


@dataclass
class LivePrediction:
    target_ts: pd.Timestamp
    model_name: str
    predicted_kw: float
    capacity_factor: float
    actual_kw: float | None
    solar_elevation_deg: float
    clearness_index: float
    features: dict[str, float]


def predict_live(
    plant: dict[str, Any],
    loaded: LoadedModel,
    target_ts: pd.Timestamp,
    weather: dict[str, float],
    context: HistoryContext,
) -> LivePrediction:
    """Geçmiş + kullanıcı girdili hedef saat satırından tek saatlik tahmin üretir."""
    capacity_kw = float(plant["installed_capacity_mw"]) * MW_TO_KW
    target_ts = pd.Timestamp(target_ts).tz_convert(context.frame.index.tz)
    target_row = pd.DataFrame([{c: float(weather[c]) for c in WEATHER_FEATURES}],
                              index=pd.DatetimeIndex([target_ts], name="ts"))
    frame = pd.concat([context.frame, target_row]).reindex(columns=context.frame.columns)
    features = build_features(frame, float(plant["latitude"]), float(plant["longitude"]), plant["timezone"])
    last = features.iloc[[-1]]

    if loaded.kind == "xgboost":
        X = last[loaded.feature_names]
        _require_complete(X)
        capacity_factor = float(loaded.model.predict(X)[0])
    elif loaded.kind == "rnn":
        window = features[loaded.feature_names].iloc[-loaded.window:]
        _require_complete(window)
        inputs = loaded.scaler.transform(window.to_numpy(dtype=float)).astype(np.float32)[None, :, :]
        with torch.no_grad():
            capacity_factor = float(loaded.model(torch.from_numpy(inputs)).item())
    elif loaded.kind == "sarimax":
        checkpoint, exog = loaded.model, loaded.feature_names
        history = features.iloc[:-1]
        _require_complete(history[exog])
        results = build_filtered_results(checkpoint, history[TARGET_COLUMN].to_numpy() / capacity_kw, history[exog])
        next_exog = checkpoint["scaler"].transform(last[exog].to_numpy(dtype=float))
        capacity_factor = float(np.asarray(results.forecast(1, exog=next_exog))[0])
    else:
        raise ValueError(f"Bilinmeyen model türü: {loaded.kind}")

    predicted_kw = float(apply_physical_constraints(np.array([capacity_factor * capacity_kw]),
                                                    np.array([weather["shortwave_radiation"]]), capacity_kw)[0])
    cos_zenith = float(last["cos_zenith"].iloc[0])
    return LivePrediction(
        target_ts=target_ts,
        model_name=loaded.name,
        predicted_kw=predicted_kw,
        capacity_factor=predicted_kw / capacity_kw,
        actual_kw=context.actual_kw,
        solar_elevation_deg=float(np.degrees(np.arcsin(np.clip(cos_zenith, -1.0, 1.0)))),
        clearness_index=float(last["clearness_index"].iloc[0]),
        features={k: float(v) for k, v in last.iloc[0].items() if k in set(loaded.feature_names) and pd.notna(v)},
    )


def _require_complete(values: pd.DataFrame) -> None:
    if values.isna().any().any():
        missing = values.columns[values.isna().any()].tolist()
        raise ValueError(f"Öznitelik hesaplanamadı (eksik geçmiş veri): {missing}")


# --------------------------------------------------------------------------- #
# Karşılaştırma tablosu (DB metrikleri + persistence referansları)
# --------------------------------------------------------------------------- #
def persistence_metrics(plant_id: int, start: Any, end: Any, capacity_kw: float) -> pd.DataFrame:
    """1 ve 24 saatlik persistence referanslarının metrikleri (aynı fiziksel kırpma ile)."""
    df = db.read_sql_df(
        """
        SELECT p.ts, p.ac_power_kw AS actual, w.shortwave_radiation AS ghi,
               p1.ac_power_kw AS lag_1h, p24.ac_power_kw AS lag_24h
        FROM power_generation AS p
        JOIN weather_measurements AS w ON w.plant_id = p.plant_id AND w.ts = p.ts
        LEFT JOIN power_generation AS p1  ON p1.plant_id  = p.plant_id AND p1.ts  = p.ts - INTERVAL '1 hour'
        LEFT JOIN power_generation AS p24 ON p24.plant_id = p.plant_id AND p24.ts = p.ts - INTERVAL '24 hours'
        WHERE p.plant_id = :pid AND p.ts >= :start AND p.ts <= :end
        ORDER BY p.ts
        """,
        {"pid": int(plant_id), "start": start, "end": end},
    ).dropna()
    if df.empty:
        return pd.DataFrame()
    reference = apply_physical_constraints(df["lag_24h"], df["ghi"], capacity_kw)
    rows = []
    for name, column in (("Persistence-24h", "lag_24h"), ("Persistence-1h", "lag_1h")):
        prediction = apply_physical_constraints(df[column], df["ghi"], capacity_kw)
        rows.append({"model_name": name, "kind": "referans",
                     **evaluate_forecast(df["actual"], prediction, capacity_kw, reference)})
    return pd.DataFrame(rows)


def comparison_table(plant_id: int, split: str, capacity_kw: float) -> pd.DataFrame:
    """Her modelin en güncel koşusunun metrikleri (``v_model_leaderboard``) + referanslar."""
    board = db.get_leaderboard(split, plant_id, latest_only=True)
    if board.empty:
        return board
    board = board.assign(kind="model")
    runs = db.get_model_runs(plant_id, status="completed")
    runs = runs[runs["run_id"].isin(board["run_id"])]
    start, end = runs[f"{split}_start"].min(), runs[f"{split}_end"].max()
    baselines = persistence_metrics(plant_id, start.to_pydatetime(), end.to_pydatetime(), capacity_kw)
    return pd.concat([board, baselines], ignore_index=True)
