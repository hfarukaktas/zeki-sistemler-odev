"""Zaman serisi ön işleme, öznitelik mühendisliği ve kronolojik bölme.

Tahmin problemi
---------------
Saat ``t`` için AC üretimi (``ac_power_kw``, saat sonu etiketli) 1 saat önceden
tahmin edilir. Tüm modellerin bilgi seti aynıdır:

* Hedef saatin meteorolojisi (``t``): Gerçek işletmede sayısal hava tahmini (NWP)
  ile sağlanır; bu çalışmada ERA5 yeniden analizi kullanıldığı için "mükemmel hava
  tahmini" varsayımı geçerlidir.
* Santral ölçümleri yalnızca ``t-1`` ve öncesinden: gecikmeli üretim, gecikmeli POA
  ve panel sıcaklığı, kaydırılmış seriden hesaplanan hareketli istatistikler.
* Takvim ve güneş geometrisi (zaman damgasından deterministik olarak hesaplanır).

Veri sızıntısı koruması
-----------------------
* Öznitelikler açık bir izin listesiyle (allowlist) tanımlanır; aynı saatin
  ``ac_power_kw``, ``dc_power_kw``, ``capacity_factor``, ``poa_irradiance_wm2`` ve
  ``module_temperature_c`` değerleri ``assert_no_leakage`` ile yasaklanır.
* Hareketli istatistikler ``shift(1)`` uygulanmış seri üzerinden hesaplanır.
* Bölme kronolojiktir (%70 / %15 / %15, karıştırma yok); ölçekleyiciler yalnızca
  Train satırlarında ``fit`` edilir.
* Hedef, kurulu güce bölünerek normalize edilir (kapasite faktörü). Bu, veriden
  öğrenilmeyen sabit bir fiziksel ölçek olduğu için sızıntı oluşturmaz.

Veri yalnızca PostgreSQL'deki ``v_training_dataset`` görünümünden okunur.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import MW_TO_KW, TEST_RATIO, TRAIN_RATIO, VAL_RATIO
from src.db import database as db
from src.etl.fetch_and_load import extraterrestrial_irradiance, solar_position

logger = logging.getLogger(__name__)

TARGET_COLUMN = "ac_power_kw"
SPLITS: tuple[str, ...] = ("train", "val", "test")

WEATHER_FEATURES: tuple[str, ...] = (
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "temperature_2m",
    "relative_humidity",
    "cloud_cover",
    "wind_speed",
)
SOLAR_FEATURES: tuple[str, ...] = ("cos_zenith", "extraterrestrial_horizontal", "clearness_index")
CYCLICAL_FEATURES: tuple[str, ...] = ("hour_sin", "hour_cos", "doy_sin", "doy_cos", "month_sin", "month_cos")
LAG_FEATURES: tuple[str, ...] = (
    "power_lag_1h",
    "power_lag_2h",
    "power_lag_24h",
    "power_lag_48h",
    "radiation_lag_1h",
    "poa_lag_1h",
    "module_temp_lag_1h",
)
ROLLING_FEATURES: tuple[str, ...] = ("rolling_mean_3h", "rolling_std_6h", "rolling_max_24h")

# Model ailelerine göre öznitelik kümeleri
TABULAR_FEATURES: tuple[str, ...] = (
    *WEATHER_FEATURES, *SOLAR_FEATURES, *CYCLICAL_FEATURES, *LAG_FEATURES, *ROLLING_FEATURES
)
SEQUENCE_FEATURES: tuple[str, ...] = (
    *WEATHER_FEATURES, *SOLAR_FEATURES, *CYCLICAL_FEATURES, "power_lag_1h", "power_lag_24h"
)
SARIMAX_EXOG: tuple[str, ...] = (
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "temperature_2m",
    "cloud_cover",
    "cos_zenith",
)

# Aynı saatin santral ölçümleri: öznitelik olarak kullanılması veri sızıntısıdır.
FORBIDDEN_SAME_HOUR_COLUMNS = frozenset(
    {"ac_power_kw", "dc_power_kw", "capacity_factor", "poa_irradiance_wm2", "module_temperature_c"}
)

# Hareketli istatistiklerin ve gecikmelerin gerektirdiği en uzun geçmiş (saat)
MAX_LOOKBACK_HOURS = 48


def assert_no_leakage(feature_names: tuple[str, ...] | list[str]) -> None:
    """Yasaklı (aynı saat) sütunlardan biri öznitelik listesindeyse hata verir."""
    leaked = sorted(set(feature_names) & FORBIDDEN_SAME_HOUR_COLUMNS)
    if leaked:
        raise ValueError(f"Veri sızıntısı: aynı saatin ölçümleri öznitelik olarak kullanılamaz: {leaked}")


# --------------------------------------------------------------------------- #
# Veri okuma
# --------------------------------------------------------------------------- #
def load_modeling_frame(plant_id: int, start: Any = None, end: Any = None) -> pd.DataFrame:
    """``v_training_dataset`` görünümünden düzenli saatlik ızgaraya oturtulmuş veri."""
    df = db.load_training_frame(plant_id, start, end)
    if df.empty:
        raise LookupError(f"plant_id={plant_id} için veritabanında veri yok. Önce ETL'i çalıştırın.")
    df = df.drop(columns=["plant_id"]).set_index("ts").sort_index()
    full_index = pd.date_range(df.index[0], df.index[-1], freq="h", name="ts")
    if len(full_index) != len(df):
        logger.warning("%d eksik saat NaN olarak eklendi (gecikmeler düzenli ızgarada hesaplanır).",
                       len(full_index) - len(df))
        df = df.reindex(full_index)
    return df


# --------------------------------------------------------------------------- #
# Öznitelikler (saf DataFrame -> DataFrame dönüşümleri)
# --------------------------------------------------------------------------- #
def add_solar_features(df: pd.DataFrame, latitude: float, longitude: float) -> pd.DataFrame:
    """Güneş geometrisi ve berraklık indeksi (aralık ortası = ts − 30 dk, ETL ile aynı kural)."""
    midpoints = pd.DatetimeIndex(df.index).tz_convert("UTC") - pd.Timedelta(minutes=30)
    sun = solar_position(midpoints, latitude, longitude)
    cos_zenith = sun["cos_zenith"].to_numpy()
    toa_horizontal = extraterrestrial_irradiance(midpoints.dayofyear.to_numpy()) * np.maximum(cos_zenith, 0.0)
    ghi = df["shortwave_radiation"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        clearness = np.where(toa_horizontal > 10.0, ghi / toa_horizontal, 0.0)
    out = df.copy()
    out["cos_zenith"] = cos_zenith
    out["extraterrestrial_horizontal"] = toa_horizontal
    out["clearness_index"] = np.clip(np.nan_to_num(clearness, nan=0.0), 0.0, 1.2)
    out.loc[np.isnan(ghi), "clearness_index"] = np.nan
    return out


def add_cyclical_features(df: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Saat, yılın günü ve ay için sin/cos kodlaması (santralin yerel saatine göre)."""
    local = pd.DatetimeIndex(df.index).tz_convert(timezone)
    hour = local.hour.to_numpy(dtype=float)
    doy = local.dayofyear.to_numpy(dtype=float)
    month = local.month.to_numpy(dtype=float)
    out = df.copy()
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24.0), np.cos(2 * np.pi * hour / 24.0)
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * (month - 1) / 12.0), np.cos(2 * np.pi * (month - 1) / 12.0)
    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Gecikme ve hareketli istatistikler; yalnızca t-1 ve öncesi kullanılır.

    Girdi düzenli saatlik ızgarada olmalıdır (``shift(n)`` = n saat önce).
    """
    out = df.copy()
    power = out[TARGET_COLUMN]
    for hours in (1, 2, 24, 48):
        out[f"power_lag_{hours}h"] = power.shift(hours)
    out["radiation_lag_1h"] = out["shortwave_radiation"].shift(1)
    out["poa_lag_1h"] = out["poa_irradiance_wm2"].shift(1)
    out["module_temp_lag_1h"] = out["module_temperature_c"].shift(1)

    past_power = power.shift(1)  # sızıntıyı önlemek için önce kaydır, sonra pencere uygula
    out["rolling_mean_3h"] = past_power.rolling(3, min_periods=3).mean()
    out["rolling_std_6h"] = past_power.rolling(6, min_periods=6).std()
    out["rolling_max_24h"] = past_power.rolling(24, min_periods=24).max()
    return out


def build_features(frame: pd.DataFrame, latitude: float, longitude: float, timezone: str) -> pd.DataFrame:
    """Ham saatlik veri -> tüm öznitelikler. Saf fonksiyon: canlı tahminde de kullanılır.

    ``frame`` index'i zaman dilimli, düzenli saatlik ``ts`` olmalı ve
    ``v_training_dataset`` sütunlarını içermelidir.
    """
    out = add_solar_features(frame, latitude, longitude)
    out = add_cyclical_features(out, timezone)
    return add_lag_and_rolling_features(out)


# --------------------------------------------------------------------------- #
# Kronolojik bölme
# --------------------------------------------------------------------------- #
def chronological_split_positions(
    n_rows: int,
    ratios: tuple[float, float, float] = (TRAIN_RATIO, VAL_RATIO, TEST_RATIO),
) -> dict[str, tuple[int, int]]:
    """Satır konumlarını sırayı bozmadan Train/Val/Test'e ayırır: {ad: (başlangıç, bitiş_hariç)}."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Bölme oranlarının toplamı 1 olmalı: {ratios}")
    n_train = int(round(n_rows * ratios[0]))
    n_val = int(round(n_rows * ratios[1]))
    if min(n_train, n_val, n_rows - n_train - n_val) <= 0:
        raise ValueError(f"{n_rows} satır üç bölüm için yetersiz.")
    return {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, n_rows)}


@dataclass
class ForecastDataset:
    """Tüm modellerin paylaştığı veri seti ve kronolojik bölme."""

    plant: dict[str, Any]
    capacity_kw: float
    frame: pd.DataFrame
    split_positions: dict[str, tuple[int, int]]
    feature_names: tuple[str, ...] = TABULAR_FEATURES
    sequence_feature_names: tuple[str, ...] = SEQUENCE_FEATURES
    sarimax_exog: tuple[str, ...] = SARIMAX_EXOG
    is_contiguous: bool = True
    notes: list[str] = field(default_factory=list)

    # --- erişim yardımcıları ---
    def split_frame(self, name: str) -> pd.DataFrame:
        start, stop = self.split_positions[name]
        return self.frame.iloc[start:stop]

    def timestamps(self, name: str) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.split_frame(name).index)

    def X(self, name: str, columns: tuple[str, ...] | list[str] | None = None) -> pd.DataFrame:
        return self.split_frame(name)[list(columns or self.feature_names)]

    def y(self, name: str) -> np.ndarray:
        """Normalize hedef: kapasite faktörü = ac_power_kw / kurulu güç (kW)."""
        return self.split_frame(name)[TARGET_COLUMN].to_numpy(dtype=float) / self.capacity_kw

    def y_kw(self, name: str) -> pd.Series:
        return self.split_frame(name)[TARGET_COLUMN]

    def fit_scaler(self, columns: tuple[str, ...] | list[str]) -> StandardScaler:
        """Ölçekleyiciyi YALNIZCA Train satırlarında fit eder."""
        scaler = StandardScaler()
        scaler.fit(self.split_frame("train")[list(columns)].to_numpy(dtype=float))
        scaler.feature_names_ = list(columns)
        return scaler

    def to_kw(self, y_normalized: np.ndarray) -> np.ndarray:
        return np.asarray(y_normalized, dtype=float) * self.capacity_kw

    # --- raporlama ---
    def split_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {}
        for name in SPLITS:
            ts = self.timestamps(name)
            info[f"{name}_start"], info[f"{name}_end"], info[f"n_{name}"] = ts[0], ts[-1], len(ts)
        return info

    def describe_splits(self) -> pd.DataFrame:
        rows = []
        for name in SPLITS:
            part = self.split_frame(name)
            rows.append(
                {
                    "bölüm": name,
                    "başlangıç": part.index[0],
                    "bitiş": part.index[-1],
                    "satır": len(part),
                    "ortalama_güç_MW": part[TARGET_COLUMN].mean() / 1000.0,
                    "gündüz_oranı": float((part["shortwave_radiation"] > 0).mean()),
                }
            )
        return pd.DataFrame(rows)

    def metadata(self) -> dict[str, Any]:
        """Artifacts klasörüne yazılacak, Streamlit'in modeli yeniden kurması için gereken bilgi."""
        return {
            "plant": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in self.plant.items()},
            "capacity_kw": self.capacity_kw,
            "target_column": TARGET_COLUMN,
            "target_scaling": "capacity_factor = ac_power_kw / capacity_kw",
            "tabular_features": list(self.feature_names),
            "sequence_features": list(self.sequence_feature_names),
            "sarimax_exog": list(self.sarimax_exog),
            "forbidden_same_hour_columns": sorted(FORBIDDEN_SAME_HOUR_COLUMNS),
            "max_lookback_hours": MAX_LOOKBACK_HOURS,
            "splits": {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in self.split_info().items()},
            "is_contiguous": self.is_contiguous,
            "notes": self.notes,
        }


def prepare_dataset(
    plant_id: int | None = None,
    plant_code: str | None = None,
    ratios: tuple[float, float, float] = (TRAIN_RATIO, VAL_RATIO, TEST_RATIO),
) -> ForecastDataset:
    """DB'den veriyi çeker, öznitelikleri üretir ve kronolojik olarak böler."""
    plant = db.get_plant(plant_id=plant_id, plant_code=plant_code)
    capacity_kw = float(plant["installed_capacity_mw"]) * MW_TO_KW
    for features in (TABULAR_FEATURES, SEQUENCE_FEATURES, SARIMAX_EXOG):
        assert_no_leakage(features)

    raw = load_modeling_frame(int(plant["plant_id"]))
    features = build_features(raw, float(plant["latitude"]), float(plant["longitude"]), plant["timezone"])
    required = [*TABULAR_FEATURES, TARGET_COLUMN]
    frame = features.dropna(subset=required)
    dropped = len(features) - len(frame)

    deltas = frame.index.to_series().diff().dropna()
    contiguous = bool((deltas == pd.Timedelta(hours=1)).all())
    notes = [f"Gecikme/hareketli pencere ısınması nedeniyle ilk {dropped} satır çıkarıldı."]
    if not contiguous:
        notes.append("Seride boşluk var: SARIMAX ardışık gözlem varsayar, RNN pencereleri boşluğu atlamaz.")
        logger.warning(notes[-1])

    positions = chronological_split_positions(len(frame), ratios)
    frame = frame.copy()
    frame["split"] = ""
    for name, (start, stop) in positions.items():
        frame.iloc[start:stop, frame.columns.get_loc("split")] = name

    return ForecastDataset(
        plant=plant,
        capacity_kw=capacity_kw,
        frame=frame,
        split_positions=positions,
        is_contiguous=contiguous,
        notes=notes,
    )
