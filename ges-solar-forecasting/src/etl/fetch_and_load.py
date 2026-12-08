"""ETL: Open-Meteo Historical Weather API + PV fiziksel üretim modeli -> PostgreSQL.

Akış
----
1. Santral meta verisi ``plants`` tablosuna yazılır (upsert).
2. Open-Meteo Historical Weather API'den (ERA5 tabanlı yeniden analiz, API anahtarı
   gerektirmez) saatlik meteorolojik veri çekilir; kısa boşluklar doldurulur ve
   fiziksel aralık kontrolleri uygulanır.
3. PVLib benzeri fiziksel modelle saatlik DC/AC üretim hesaplanır:
   güneş konumu (NOAA) -> geliş açısı -> Hay-Davies POA transpozisyonu ->
   ASHRAE geliş açısı kaybı (IAM) -> Faiman hücre sıcaklığı -> PVWatts DC
   (sıcaklık katsayısı, kayıplar, kirlenme, degradasyon) -> PVWatts inverter verim
   eğrisi + AC kırpma -> bulutluluğa bağlı alt-saatlik değişkenlik, arızalar ve
   sayaç gürültüsü.
4. Tüm satırlar ``ON CONFLICT DO NOTHING`` ile idempotent yazılır.
5. Veri kalitesi SQL sorgularıyla doğrulanır: satır sayısı, eksik saat/değer,
   gece üretimi = 0, kapasite faktörü ve performans oranı (PR).

Zaman damgası kuralı: Open-Meteo ışınım değerleri bir ÖNCEKİ saatin ortalamasıdır,
yani ``ts`` saat sonunu etiketler. Güneş geometrisi aralık ortasında (ts − 30 dk)
hesaplanır; ``ac_power_kw`` aynı saatin ortalama gücüdür (= saatlik enerji, kWh).

Not (model eğitimi için): ``power_generation.poa_irradiance_wm2`` ve
``module_temperature_c`` santralde ölçülen büyüklükleri temsil eder ve gerçek
üretimle aynı alt-saatlik değişkenliği taşır; aynı saatin öznitelikleri olarak
kullanılmaları veri sızıntısı olur (yalnızca gecikmeli halleri kullanılabilir).

Kullanım (proje kökünden):
    python -m src.etl.fetch_and_load
    python -m src.etl.fetch_and_load --plant karapinar --start 2024-01-01 --end 2025-12-31
    python -m src.etl.fetch_and_load --all-plants --overwrite
    python -m src.etl.fetch_and_load --kaggle-dir data/raw/kaggle --kaggle-plant 1
"""

from __future__ import annotations

import argparse
import logging
import math
import time
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.signal import lfilter
from urllib3.util.retry import Retry

from src.config import MW_TO_KW, OPEN_METEO_ARCHIVE_URL, PLANT_CATALOG, RAW_DATA_DIR, PlantConfig, settings
from src.db import database as db

logger = logging.getLogger(__name__)

# Open-Meteo değişken adı -> weather_measurements sütunu
OPEN_METEO_VARIABLES: dict[str, str] = {
    "shortwave_radiation": "shortwave_radiation",
    "direct_normal_irradiance": "direct_normal_irradiance",
    "diffuse_radiation": "diffuse_radiation",
    "temperature_2m": "temperature_2m",
    "relative_humidity_2m": "relative_humidity",
    "cloud_cover": "cloud_cover",
    "wind_speed_10m": "wind_speed",
}
RADIATION_COLUMNS = ("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation")
PV_INPUT_COLUMNS = ("shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation", "temperature_2m", "wind_speed")
MAX_DAYS_PER_REQUEST = 366
SOLAR_CONSTANT = 1361.0  # W/m²
KAGGLE_TIMEZONE = "Asia/Kolkata"


# =========================================================================== #
# 1) Open-Meteo Historical Weather API
# =========================================================================== #
def _build_session() -> requests.Session:
    """Geçici hatalarda (429/5xx) üstel bekleme ile yeniden deneyen HTTP oturumu."""
    retry = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "ges-solar-forecasting-etl/1.0"
    return session


def _parse_date_range(start: str | date, end: str | date) -> tuple[date, date]:
    start_d = start if isinstance(start, date) else date.fromisoformat(str(start))
    end_d = end if isinstance(end, date) else date.fromisoformat(str(end))
    if end_d < start_d:
        raise ValueError(f"Bitiş tarihi ({end_d}) başlangıçtan ({start_d}) önce olamaz.")
    if end_d >= date.today():
        raise ValueError(f"Bitiş tarihi ({end_d}) bugünden önce olmalı (arşiv API'si geçmiş veriyi sunar).")
    if (end_d - start_d).days + 1 < 730:
        logger.warning("Seçilen aralık %d gün; proje gereksinimi en az 2 yıllık (730 gün) veridir.",
                       (end_d - start_d).days + 1)
    return start_d, end_d


def _date_chunks(start: date, end: date, max_days: int = MAX_DAYS_PER_REQUEST) -> Iterator[tuple[date, date]]:
    current = start
    while current <= end:
        chunk_end = min(current + timedelta(days=max_days - 1), end)
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def fetch_open_meteo_hourly(
    latitude: float,
    longitude: float,
    start: str | date,
    end: str | date,
    session: requests.Session | None = None,
    timeout_sec: float = 60.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Open-Meteo arşivinden saatlik veri çeker (UTC, m/s). Dönüş: (DataFrame, meta)."""
    start_d, end_d = _parse_date_range(start, end)
    own_session = session is None
    session = session or _build_session()
    frames: list[pd.DataFrame] = []
    meta: dict[str, Any] = {}
    try:
        for chunk_start, chunk_end in _date_chunks(start_d, end_d):
            params = {
                "latitude": latitude,
                "longitude": longitude,
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
                "hourly": ",".join(OPEN_METEO_VARIABLES),
                "timezone": "GMT",
                "timeformat": "unixtime",
                "wind_speed_unit": "ms",
            }
            logger.info("Open-Meteo isteği: %s → %s", chunk_start, chunk_end)
            response = session.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_sec)
            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError(f"Open-Meteo geçersiz yanıt döndürdü (HTTP {response.status_code}).") from exc
            if response.status_code != 200 or payload.get("error"):
                raise RuntimeError(f"Open-Meteo hatası (HTTP {response.status_code}): {payload.get('reason')}")

            hourly = payload["hourly"]
            frame = pd.DataFrame({"ts": pd.to_datetime(hourly["time"], unit="s", utc=True)})
            for api_name, column in OPEN_METEO_VARIABLES.items():
                if api_name not in hourly:
                    raise RuntimeError(f"Open-Meteo yanıtında '{api_name}' değişkeni yok.")
                frame[column] = pd.to_numeric(pd.Series(hourly[api_name], dtype="object"), errors="coerce")
            frames.append(frame)
            meta = {
                "grid_latitude": payload.get("latitude"),
                "grid_longitude": payload.get("longitude"),
                "grid_elevation_m": payload.get("elevation"),
                "units": payload.get("hourly_units", {}),
            }
    finally:
        if own_session:
            session.close()

    data = pd.concat(frames, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    meta.update({"requests": len(frames), "rows": len(data)})
    return data, meta


def clean_weather(
    raw: pd.DataFrame,
    start: str | date,
    end: str | date,
    max_gap_hours: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Saatlik ızgaraya oturtma, fiziksel aralık kontrolü ve kısa boşluk doldurma."""
    start_d, end_d = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    expected_index = pd.date_range(
        pd.Timestamp(start_d, tz="UTC"),
        pd.Timestamp(end_d, tz="UTC") + pd.Timedelta(hours=23),
        freq="h",
        name="ts",
    )
    columns = list(OPEN_METEO_VARIABLES.values())
    df = raw.set_index("ts").sort_index()
    df = df[~df.index.duplicated(keep="first")].reindex(expected_index)[columns]

    report: dict[str, Any] = {
        "expected_hours": len(expected_index),
        "missing_hours": int(df.isna().all(axis=1).sum()),
        "nulls_before": {k: int(v) for k, v in df.isna().sum().items() if v},
    }

    # Fiziksel aralık: sınırlı değişkenler kırpılır, kaba hatalar NaN yapılır.
    for column in RADIATION_COLUMNS:
        df[column] = df[column].clip(lower=0.0)
    df["relative_humidity"] = df["relative_humidity"].clip(0.0, 100.0)
    df["cloud_cover"] = df["cloud_cover"].clip(0.0, 100.0)
    df["wind_speed"] = df["wind_speed"].clip(lower=0.0)
    gross = ~df["temperature_2m"].between(-60.0, 60.0) & df["temperature_2m"].notna()
    df.loc[gross, "temperature_2m"] = np.nan
    report["gross_errors"] = int(gross.sum())

    df = df.interpolate(method="time", limit=max_gap_hours, limit_area="inside")
    # Yaygın ışınım toplam ışınımı aşamaz.
    df["diffuse_radiation"] = np.minimum(df["diffuse_radiation"], df["shortwave_radiation"])

    report["nulls_after"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    return df.reset_index(), report


# =========================================================================== #
# 2) PV fiziksel üretim modeli (PVLib benzeri, yalnızca numpy)
# =========================================================================== #
@dataclass(frozen=True)
class PVSystemParams:
    """Sabit eğimli, kristal silisyum GES için model parametreleri."""

    dc_ac_ratio: float = 1.20               # DC/AC oranı (ILR); AC anma gücü = DC / 1.20
    gamma_pdc: float = -0.0037              # Güç sıcaklık katsayısı (1/°C), mono-Si
    albedo: float = 0.20                    # Zemin yansıtma katsayısı (bozkır)
    iam_b0: float = 0.05                    # ASHRAE geliş açısı kaybı parametresi
    faiman_u0: float = 25.0                 # Faiman sabit ısı kaybı katsayısı, W/(m²·K)
    faiman_u1: float = 6.84                 # Faiman rüzgâra bağlı katsayı, W·s/(m³·K)
    inverter_eta_nom: float = 0.96          # PVWatts inverter anma verimi
    inverter_eta_ref: float = 0.9637        # PVWatts referans verim
    mismatch_loss: float = 0.02
    dc_wiring_loss: float = 0.015
    lid_loss: float = 0.015                 # Işığa bağlı ilk bozulma
    nameplate_loss: float = 0.01
    ac_loss: float = 0.01                   # Trafo + AC kablo kayıpları
    soiling_mean: float = 0.025             # Ortalama kirlenme kaybı
    soiling_amplitude: float = 0.015        # Mevsimsel genlik (kurak yaz döneminde en yüksek)
    annual_degradation: float = 0.005       # Yıllık panel degradasyonu
    variability_base_std: float = 0.015     # Açık gökte alt-saatlik ışınım sapması (göreli)
    variability_cloud_std: float = 0.10     # Parçalı bulutta ek sapma (bulutluluk %50'de en yüksek)
    variability_ar_phi: float = 0.7         # Sapmanın saatlik otokorelasyonu, AR(1)
    meter_noise_std: float = 0.005          # Sayaç ölçüm gürültüsü (göreli)
    outage_daily_probability: float = 0.01  # Bir günde arıza/kısıtlama olayı olasılığı
    random_seed: int = settings.random_seed

    @property
    def dc_loss_factor(self) -> float:
        return (
            (1 - self.mismatch_loss)
            * (1 - self.dc_wiring_loss)
            * (1 - self.lid_loss)
            * (1 - self.nameplate_loss)
        )


def solar_position(times: pd.DatetimeIndex, latitude: float, longitude: float) -> pd.DataFrame:
    """NOAA (Spencer serileri) güneş konumu. Açılar derece; azimut kuzeyden saat yönünde."""
    utc = times.tz_convert("UTC") if times.tz is not None else times.tz_localize("UTC")
    hour = (utc.hour + utc.minute / 60.0 + utc.second / 3600.0).to_numpy(dtype=float)
    doy = utc.dayofyear.to_numpy(dtype=float)
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hour - 12.0) / 24.0)

    eot_min = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    declination = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )
    true_solar_time_min = hour * 60.0 + eot_min + 4.0 * longitude
    hour_angle = np.deg2rad(true_solar_time_min / 4.0 - 180.0)
    lat = np.deg2rad(latitude)

    cos_zenith = np.clip(
        np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle), -1.0, 1.0
    )
    zenith = np.rad2deg(np.arccos(cos_zenith))
    azimuth = (
        np.rad2deg(
            np.arctan2(np.sin(hour_angle), np.cos(hour_angle) * np.sin(lat) - np.tan(declination) * np.cos(lat))
        )
        + 180.0
    ) % 360.0
    return pd.DataFrame(
        {
            "zenith": zenith,
            "azimuth": azimuth,
            "cos_zenith": cos_zenith,
            "declination": np.rad2deg(declination),
            "hour_angle": np.rad2deg(hour_angle),
            "equation_of_time_min": eot_min,
        },
        index=times,
    )


def extraterrestrial_irradiance(day_of_year: np.ndarray) -> np.ndarray:
    """Atmosfer dışı normal ışınım (Spencer 1971), W/m²."""
    b = 2.0 * np.pi * (np.asarray(day_of_year, dtype=float) - 1.0) / 365.0
    return SOLAR_CONSTANT * (
        1.00011 + 0.034221 * np.cos(b) + 0.00128 * np.sin(b) + 0.000719 * np.cos(2 * b) + 0.000077 * np.sin(2 * b)
    )


def cos_angle_of_incidence(
    surface_tilt: float, surface_azimuth: float, zenith: np.ndarray, azimuth: np.ndarray
) -> np.ndarray:
    """Güneş ışınının panel normaliyle yaptığı açının kosinüsü."""
    tilt, zen = np.deg2rad(surface_tilt), np.deg2rad(zenith)
    value = np.cos(zen) * np.cos(tilt) + np.sin(zen) * np.sin(tilt) * np.cos(np.deg2rad(azimuth - surface_azimuth))
    return np.clip(value, -1.0, 1.0)


def poa_irradiance_hay_davies(
    ghi: np.ndarray,
    dni: np.ndarray,
    dhi: np.ndarray,
    cos_zenith: np.ndarray,
    cos_aoi: np.ndarray,
    dni_extra: np.ndarray,
    surface_tilt: float,
    albedo: float,
) -> dict[str, np.ndarray]:
    """Hay-Davies anizotropik gök modeliyle panel düzlemi (POA) ışınım bileşenleri."""
    sun_up = cos_zenith > 0.0
    cos_aoi_pos = np.maximum(cos_aoi, 0.0)
    cos_tilt = np.cos(np.deg2rad(surface_tilt))

    beam = np.where(sun_up, dni * cos_aoi_pos, 0.0)
    anisotropy = np.clip(np.where(sun_up, dni / dni_extra, 0.0), 0.0, 1.0)
    rb = np.where(sun_up, cos_aoi_pos / np.maximum(cos_zenith, 0.01745), 0.0)
    sky_diffuse = np.maximum(dhi * (anisotropy * rb + (1.0 - anisotropy) * (1.0 + cos_tilt) / 2.0), 0.0)
    ground = np.maximum(ghi * albedo * (1.0 - cos_tilt) / 2.0, 0.0)
    return {
        "poa_beam": beam,
        "poa_sky_diffuse": sky_diffuse,
        "poa_ground_diffuse": ground,
        "poa_global": beam + sky_diffuse + ground,
    }


def iam_ashrae(cos_aoi: np.ndarray, b0: float) -> np.ndarray:
    """ASHRAE geliş açısı düzeltmesi: IAM = 1 − b0·(1/cos θ − 1), [0, 1] aralığında."""
    with np.errstate(divide="ignore", invalid="ignore"):
        iam = 1.0 - b0 * (1.0 / cos_aoi - 1.0)
    return np.where(cos_aoi > 0.0, np.clip(iam, 0.0, 1.0), 0.0)


def cell_temperature_faiman(poa_global: np.ndarray, temp_air: np.ndarray, wind_speed: np.ndarray,
                            u0: float, u1: float) -> np.ndarray:
    """Faiman (IEC 61853) hücre sıcaklığı modeli, °C."""
    return temp_air + poa_global / (u0 + u1 * np.maximum(wind_speed, 0.0))


def pvwatts_dc(effective_irradiance: np.ndarray, temp_cell: np.ndarray, pdc0_kw: float, gamma_pdc: float) -> np.ndarray:
    """PVWatts DC modeli: P_dc = P_dc0 · (G_eff / 1000) · [1 + γ (T_hücre − 25)], kW."""
    return pdc0_kw * effective_irradiance / 1000.0 * (1.0 + gamma_pdc * (temp_cell - 25.0))


def pvwatts_inverter(pdc_kw: np.ndarray, pac0_kw: float, eta_nom: float, eta_ref: float) -> np.ndarray:
    """PVWatts inverter verim eğrisi (Dobos 2014) + AC anma gücünde kırpma, kW."""
    pdc = np.asarray(pdc_kw, dtype=float)
    pac = np.zeros_like(pdc)
    producing = pdc > 0.0
    zeta = pdc[producing] / (pac0_kw / eta_nom)
    eta = eta_nom / eta_ref * (-0.0162 * zeta - 0.0059 / zeta + 0.9858)
    pac[producing] = eta * pdc[producing]
    return np.clip(pac, 0.0, pac0_kw)


def _cloud_variability(cloud_cover: np.ndarray, rng: np.random.Generator, params: PVSystemParams) -> np.ndarray:
    """Saatlik ERA5 ortalamasının yakalayamadığı alt-saatlik ışınım değişkenliği.

    Göreli sapma AR(1) süreci izler; standart sapması bulutluluk %50 civarında en
    yüksektir (parçalı bulut), açık ve kapalı gökte en düşüktür.
    """
    c = np.clip(np.nan_to_num(cloud_cover, nan=50.0) / 100.0, 0.0, 1.0)
    sigma = params.variability_base_std + params.variability_cloud_std * 4.0 * c * (1.0 - c)
    phi = params.variability_ar_phi
    shocks = rng.standard_normal(len(c))
    ar1 = lfilter([math.sqrt(1.0 - phi**2)], [1.0, -phi], shocks)
    return np.clip(1.0 + sigma * ar1, 0.3, 1.4)


def _outage_availability(
    index: pd.DatetimeIndex, timezone: str, rng: np.random.Generator, probability: float
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Rastgele inverter arızası / şebeke kısıtlaması olayları (gündüz saatlerinde)."""
    availability = np.ones(len(index))
    local = index.tz_convert(timezone)
    days = pd.Index(local.normalize().unique())
    events: list[dict[str, Any]] = []
    for day in days[rng.random(len(days)) < probability]:
        start = day + pd.Timedelta(hours=int(rng.integers(8, 16)))
        duration = int(rng.integers(2, 9))
        level = 0.0 if rng.random() < 0.1 else float(rng.uniform(0.4, 0.9))
        mask = (local >= start) & (local < start + pd.Timedelta(hours=duration))
        availability[mask] = level
        events.append({"start_local": start.isoformat(), "duration_h": duration, "availability": round(level, 3)})
    return availability, events


def simulate_pv_output(
    weather: pd.DataFrame,
    plant: PlantConfig,
    params: PVSystemParams | None = None,
    return_components: bool = False,
) -> pd.DataFrame:
    """Saatlik meteoroloji verisinden santral DC/AC üretimini hesaplar.

    ``weather`` sütunları: ts (UTC, saat sonu) + weather_measurements sütunları.
    ``return_components=True`` ise güneş açıları ve POA bileşenleri de döndürülür.
    """
    params = params or PVSystemParams()
    # Santrale özgü ama tekrarlanabilir tohum: aynı tohumla farklı santraller aynı
    # gürültü/arıza dizisini almasın (zlib.crc32, hash()'in aksine süreçten bağımsızdır).
    rng = np.random.default_rng([params.random_seed, zlib.crc32(plant.code.encode("utf-8"))])
    df = weather.sort_values("ts").reset_index(drop=True)
    index = pd.DatetimeIndex(df["ts"])
    midpoints = index - pd.Timedelta(minutes=30)

    ghi = df["shortwave_radiation"].to_numpy(dtype=float)
    dni = df["direct_normal_irradiance"].to_numpy(dtype=float)
    dhi = df["diffuse_radiation"].to_numpy(dtype=float)
    temp_air = df["temperature_2m"].to_numpy(dtype=float)
    wind = df["wind_speed"].to_numpy(dtype=float)
    cloud = df["cloud_cover"].to_numpy(dtype=float)

    sun = solar_position(midpoints, plant.latitude, plant.longitude)
    doy = midpoints.dayofyear.to_numpy()
    dni_extra = extraterrestrial_irradiance(doy)
    cos_aoi = cos_angle_of_incidence(plant.panel_tilt_deg, plant.panel_azimuth_deg,
                                     sun["zenith"].to_numpy(), sun["azimuth"].to_numpy())
    poa = poa_irradiance_hay_davies(ghi, dni, dhi, sun["cos_zenith"].to_numpy(), cos_aoi, dni_extra,
                                    plant.panel_tilt_deg, params.albedo)
    iam = iam_ashrae(cos_aoi, params.iam_b0)
    effective = poa["poa_beam"] * iam + poa["poa_sky_diffuse"] + poa["poa_ground_diffuse"]

    soiling = params.soiling_mean + params.soiling_amplitude * np.cos(2.0 * np.pi * (doy - 200) / 365.0)
    variability = _cloud_variability(cloud, rng, params)
    poa_measured = poa["poa_global"] * variability
    effective = effective * (1.0 - soiling) * variability

    temp_cell = cell_temperature_faiman(poa_measured, temp_air, wind, params.faiman_u0, params.faiman_u1)
    years = ((index - index[0]) / pd.Timedelta(days=365.25)).to_numpy(dtype=float)
    degradation = (1.0 - params.annual_degradation) ** years

    pdc0_kw = plant.installed_capacity_mw * MW_TO_KW
    pac0_kw = pdc0_kw / params.dc_ac_ratio
    availability, events = _outage_availability(index, plant.timezone, rng, params.outage_daily_probability)
    p_dc = pvwatts_dc(effective, temp_cell, pdc0_kw, params.gamma_pdc) * params.dc_loss_factor * degradation
    p_dc = np.maximum(p_dc, 0.0) * availability
    p_ac = pvwatts_inverter(p_dc, pac0_kw, params.inverter_eta_nom, params.inverter_eta_ref) * (1.0 - params.ac_loss)
    p_ac = np.clip(p_ac * (1.0 + rng.normal(0.0, params.meter_noise_std, len(p_ac))), 0.0, pac0_kw)

    # Fiziksel kısıt: ışınım yoksa üretim de yoktur (gece = 0).
    night = ghi <= 0.0
    poa_measured[night] = 0.0
    p_dc[night] = 0.0
    p_ac[night] = 0.0

    # Girdisi eksik saatlerde üretim hesaplanmaz.
    incomplete = df[list(PV_INPUT_COLUMNS)].isna().any(axis=1).to_numpy()
    for array in (poa_measured, temp_cell, p_dc, p_ac):
        array[incomplete] = np.nan

    out = pd.DataFrame(
        {
            "ts": index,
            "ac_power_kw": np.round(p_ac, 3),
            "dc_power_kw": np.round(p_dc, 3),
            "capacity_factor": np.round(p_ac / pdc0_kw, 6),
            "poa_irradiance_wm2": np.round(poa_measured, 2),
            "module_temperature_c": np.round(temp_cell, 2),
            "data_source": "pv_physical_model",
        }
    )
    if return_components:
        components = pd.DataFrame(
            {
                "solar_zenith": sun["zenith"].to_numpy(),
                "solar_azimuth": sun["azimuth"].to_numpy(),
                "cos_aoi": cos_aoi,
                "dni_extra": dni_extra,
                "iam": iam,
                "soiling": soiling,
                "variability": variability,
                "availability": availability,
                "effective_irradiance": effective,
                **{k: v for k, v in poa.items()},
            }
        )
        out = pd.concat([out, components], axis=1)
    # attrs, pd.concat sonrasında korunmadığı için en sonda atanır.
    out.attrs["outage_events"] = events
    out.attrs["ac_rating_kw"] = pac0_kw
    return out


# =========================================================================== #
# 3) Veri kalitesi doğrulaması (SQL üzerinden)
# =========================================================================== #
def validate_plant_data(
    plant_id: int,
    start: str | date | None = None,
    end: str | date | None = None,
    expected_hours: int | None = None,
    required_weather_columns: Sequence[str] = db.WEATHER_COLUMNS,
    pr_range: tuple[float, float] | None = (0.70, 0.90),
) -> dict[str, Any]:
    """Veritabanındaki veriyi doğrular; kontrol sonuçlarını ve özet tabloları döndürür."""
    start_ts = pd.Timestamp(str(start), tz="UTC").to_pydatetime() if start else None
    end_ts = (pd.Timestamp(str(end), tz="UTC") + pd.Timedelta(days=1)).to_pydatetime() if end else None
    def window(alias: str = "") -> str:
        prefix = f"{alias}." if alias else ""
        return (
            f"{prefix}plant_id = :pid"
            f" AND (CAST(:start AS timestamptz) IS NULL OR {prefix}ts >= CAST(:start AS timestamptz))"
            f" AND (CAST(:end AS timestamptz) IS NULL OR {prefix}ts < CAST(:end AS timestamptz))"
        )

    params = {"pid": int(plant_id), "start": start_ts, "end": end_ts}
    capacity_kw = db.get_plant_capacity_kw(plant_id)

    null_exprs = ", ".join(f"COUNT(*) - COUNT({c}) AS {c}" for c in db.WEATHER_COLUMNS)
    weather = db.fetch_one(f"SELECT COUNT(*) AS n_rows, MIN(ts) AS first_ts, MAX(ts) AS last_ts, {null_exprs} "
                           f"FROM weather_measurements WHERE {window()}", params)
    power_null_exprs = ", ".join(f"COUNT(*) - COUNT({c}) AS {c}" for c in db.POWER_COLUMNS)
    power = db.fetch_one(f"SELECT COUNT(*) AS n_rows, {power_null_exprs} FROM power_generation WHERE {window()}", params)

    joined = db.fetch_one(
        f"""
        SELECT COUNT(*)                                                                 AS joined_rows,
               COUNT(*) FILTER (WHERE w.shortwave_radiation = 0)                        AS night_hours,
               COUNT(*) FILTER (WHERE w.shortwave_radiation = 0 AND p.ac_power_kw > 0)  AS night_hours_with_power,
               COALESCE(MAX(p.ac_power_kw) FILTER (WHERE w.shortwave_radiation = 0), 0) AS max_night_power_kw,
               COUNT(*) FILTER (WHERE p.ac_power_kw > 0)                                AS producing_hours,
               MAX(p.ac_power_kw)                                                       AS peak_power_kw,
               MAX(p.capacity_factor)                                                   AS max_capacity_factor
        FROM power_generation AS p
        JOIN weather_measurements AS w ON w.plant_id = p.plant_id AND w.ts = p.ts
        WHERE {window('p')}
        """,
        params,
    )

    missing_hours = None
    if start_ts and end_ts:
        missing_hours = int(db.fetch_scalar(
            """
            SELECT COUNT(*)
            FROM generate_series(CAST(:start AS timestamptz),
                                 CAST(:end AS timestamptz) - INTERVAL '1 hour',
                                 INTERVAL '1 hour') AS g(ts)
            LEFT JOIN power_generation AS p ON p.plant_id = :pid AND p.ts = g.ts
            WHERE p.ts IS NULL
            """,
            params,
        ))

    yearly = db.read_sql_df(
        f"""
        SELECT CAST(EXTRACT(YEAR FROM p.ts AT TIME ZONE 'UTC') AS integer)                AS year,
               COUNT(*)                                                                   AS n_hours,
               SUM(p.ac_power_kw) / 1000.0                                                AS energy_mwh,
               SUM(p.ac_power_kw) / :capacity_kw                                          AS specific_yield_kwh_kwp,
               AVG(p.capacity_factor) * 100.0                                             AS capacity_factor_pct,
               SUM(w.shortwave_radiation) / 1000.0                                        AS ghi_kwh_m2,
               SUM(p.poa_irradiance_wm2) / 1000.0                                         AS poa_kwh_m2,
               SUM(p.ac_power_kw) / NULLIF(SUM(p.poa_irradiance_wm2) / 1000.0 * :capacity_kw, 0)
                                                                                          AS performance_ratio
        FROM power_generation AS p
        JOIN weather_measurements AS w ON w.plant_id = p.plant_id AND w.ts = p.ts
        WHERE {window('p')}
        GROUP BY 1
        ORDER BY 1
        """,
        {**params, "capacity_kw": capacity_kw},
    )

    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str, critical: bool = True) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail, "critical": critical})

    if expected_hours is not None:
        add("Meteoroloji satır sayısı", weather["n_rows"] == expected_hours, f"{weather['n_rows']} / {expected_hours}")
        add("Üretim satır sayısı", power["n_rows"] == expected_hours, f"{power['n_rows']} / {expected_hours}")
    if missing_hours is not None and expected_hours is not None:
        add("Eksik saat (zaman serisi boşluğu)", missing_hours == 0, f"{missing_hours} saat")
    weather_nulls = {c: weather[c] for c in required_weather_columns if weather[c]}
    add("Meteorolojide eksik değer", not weather_nulls, str(weather_nulls or "yok"))
    power_nulls = {c: power[c] for c in ("ac_power_kw", "capacity_factor") if power[c]}
    add("Üretimde eksik değer", not power_nulls, str(power_nulls or "yok"))
    add(
        "Gece üretimi = 0 (GHI = 0 iken AC > 0 olmamalı)",
        joined["night_hours_with_power"] == 0,
        f"{joined['night_hours_with_power']} / {joined['night_hours']} gece saati, "
        f"en yüksek gece gücü {joined['max_night_power_kw']:.3f} kW",
    )
    # Bağımsız gece kontrolü: güneş saatin başında, ortasında ve sonunda ufkun altındaysa
    # (zenit > 90.833°, kırılma payıyla) hem GHI hem üretim 0 olmalı. Bu kontrol ayrıca
    # saat sonu zaman damgası kuralının (ts = önceki saatin ortalaması) doğruluğunu sınar.
    plant_row = db.get_plant(plant_id=plant_id)
    series = db.read_sql_df(
        f"""
        SELECT p.ts, w.shortwave_radiation, p.ac_power_kw
        FROM power_generation AS p
        JOIN weather_measurements AS w ON w.plant_id = p.plant_id AND w.ts = p.ts
        WHERE {window('p')}
        """,
        params,
    )
    if not series.empty:
        ts_utc = pd.DatetimeIndex(series["ts"]).tz_convert("UTC")
        zeniths = np.column_stack([
            solar_position(ts_utc - pd.Timedelta(minutes=offset), plant_row["latitude"], plant_row["longitude"])[
                "zenith"
            ].to_numpy()
            for offset in (60, 30, 0)
        ])
        dark = (zeniths > 90.833).all(axis=1)
        dark_power = int(((series["ac_power_kw"] > 0).to_numpy() & dark).sum())
        dark_ghi = int(((series["shortwave_radiation"] > 0).to_numpy() & dark).sum())
        add(
            "Gece üretimi = 0 (geometrik: güneş saatin tamamında ufkun altında)",
            dark_power == 0 and dark_ghi == 0,
            f"{int(dark.sum())} karanlık saatte AC > 0: {dark_power}, GHI > 0: {dark_ghi}",
        )

    max_cf = joined["max_capacity_factor"] or 0.0
    add("Kapasite faktörü ≤ 1", max_cf <= 1.0, f"maks. {max_cf:.3f}")
    if pr_range is not None and not yearly.empty:
        full_years = yearly[yearly["n_hours"] >= 8760]
        prs = full_years["performance_ratio"].dropna()
        in_range = bool(((prs >= pr_range[0]) & (prs <= pr_range[1])).all()) if not prs.empty else True
        add(
            f"Performans oranı {pr_range[0]:.2f}–{pr_range[1]:.2f} aralığında",
            in_range,
            ", ".join(f"{int(y)}: {p:.3f}" for y, p in zip(full_years["year"], prs)) or "tam yıl yok",
            critical=False,
        )

    return {
        "plant_id": int(plant_id),
        "weather": weather,
        "power": power,
        "joined": joined,
        "missing_hours": missing_hours,
        "yearly": yearly,
        "checks": checks,
        "passed": all(c["passed"] for c in checks if c["critical"]),
    }


def print_quality_report(report: dict[str, Any]) -> None:
    w, p, j = report["weather"], report["power"], report["joined"]
    print(f"\n=== Veri kalitesi raporu (plant_id={report['plant_id']}) ===")
    print(f"Meteoroloji : {w['n_rows']} satır, {w['first_ts']} → {w['last_ts']}")
    print(f"Üretim      : {p['n_rows']} satır, üretim yapılan saat: {j['producing_hours']}, "
          f"tepe güç: {(j['peak_power_kw'] or 0) / 1000:.1f} MW")
    for check in report["checks"]:
        mark = "✓" if check["passed"] else ("✗" if check["critical"] else "!")
        print(f"  [{mark}] {check['check']}: {check['detail']}")
    if not report["yearly"].empty:
        table = report["yearly"].copy()
        print("\nYıllık özet (UTC yılı):")
        print(table.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print("SONUÇ:", "BAŞARILI" if report["passed"] else "HATALI")


# =========================================================================== #
# 4) Orkestrasyon
# =========================================================================== #
def run_etl(
    plant_code: str,
    start: str | date,
    end: str | date,
    params: PVSystemParams | None = None,
    overwrite: bool = False,
    validate: bool = True,
) -> dict[str, Any]:
    """Tek santral için uçtan uca ETL: API -> temizleme -> PV modeli -> PostgreSQL -> doğrulama."""
    if plant_code not in PLANT_CATALOG:
        raise ValueError(f"Bilinmeyen santral: {plant_code}. Geçerli: {', '.join(PLANT_CATALOG)}")
    plant = PLANT_CATALOG[plant_code]
    params = params or PVSystemParams()
    started = time.perf_counter()

    db.init_schema()
    plant_id = db.upsert_plant(plant)
    logger.info("Santral: %s (plant_id=%d, %.0f MWp)", plant.name, plant_id, plant.installed_capacity_mw)

    raw, meta = fetch_open_meteo_hourly(plant.latitude, plant.longitude, start, end)
    logger.info("Open-Meteo: %d satır, ızgara noktası (%.4f, %.4f), rakım %s m",
                meta["rows"], meta["grid_latitude"], meta["grid_longitude"], meta["grid_elevation_m"])
    weather, cleaning = clean_weather(raw, start, end)
    power = simulate_pv_output(weather, plant, params)

    inserted_weather = db.insert_weather(weather.assign(data_source="open-meteo"), plant_id, overwrite=overwrite)
    power_rows = power.dropna(subset=["ac_power_kw"])
    inserted_power = db.insert_power(power_rows, plant_id, overwrite=overwrite)

    summary: dict[str, Any] = {
        "plant_code": plant_code,
        "plant_id": plant_id,
        "start": str(start),
        "end": str(end),
        "api_meta": meta,
        "cleaning": cleaning,
        "weather_rows": len(weather),
        "weather_written": inserted_weather,
        "power_rows": len(power_rows),
        "power_written": inserted_power,
        "outage_events": power.attrs.get("outage_events", []),
        "pv_params": asdict(params),
        "duration_sec": round(time.perf_counter() - started, 2),
    }
    if validate:
        summary["quality"] = validate_plant_data(plant_id, start, end, expected_hours=cleaning["expected_hours"])
    return summary


def print_etl_summary(summary: dict[str, Any]) -> None:
    verb = "yazıldı/güncellendi" if summary.get("overwrite") else "yeni eklendi"
    cleaning = summary["cleaning"]
    print(f"\n=== ETL özeti: {summary['plant_code']} ({summary['start']} → {summary['end']}) ===")
    print(f"Open-Meteo     : {summary['api_meta']['requests']} istek, {summary['api_meta']['rows']} satır; "
          f"eksik saat {cleaning['missing_hours']}, temizleme öncesi boş {cleaning['nulls_before'] or 'yok'}, "
          f"sonrası {cleaning['nulls_after'] or 'yok'}")
    print(f"weather        : {summary['weather_rows']} satır işlendi, {summary['weather_written']} satır {verb}")
    print(f"power          : {summary['power_rows']} satır işlendi, {summary['power_written']} satır {verb}")
    print(f"Arıza olayları : {len(summary['outage_events'])} adet")
    print(f"Süre           : {summary['duration_sec']} sn")


# =========================================================================== #
# 5) Opsiyonel: Kaggle "Solar Power Generation Data" yükleyici
# =========================================================================== #
def _parse_kaggle_datetime(values: pd.Series) -> pd.Series:
    """Kaggle veri setindeki iki farklı tarih biçimini (gg-aa-yyyy SS:dd ve ISO) çözer."""
    for fmt in ("%d-%m-%Y %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return pd.to_datetime(values, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(values, dayfirst=True, format="mixed")


def _to_hourly_mean(frame: pd.DataFrame, min_samples: int = 3) -> pd.DataFrame:
    """15 dakikalık kayıtları saat sonu etiketli saatlik ortalamaya çevirir.

    Bir saatin ortalaması ancak 4 ölçümden en az ``min_samples`` tanesi varsa (%75
    kapsama) alınır. Hindistan saati UTC+5:30 olduğundan UTC saat dilimlerine bölünce
    veri setinin baş ve sonundaki yarım saatler bu kuralla elenir.
    """
    resampler = frame.resample("h", closed="left", label="right")
    means = resampler.mean()
    counts = resampler.count().min(axis=1)
    return means[counts >= min_samples]


def prepare_kaggle_hourly(generation: pd.DataFrame, weather: pd.DataFrame,
                          timezone: str = KAGGLE_TIMEZONE) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Kaggle inverter bazlı 15 dk verisini santral bazlı saatlik tablolara dönüştürür."""
    required_gen = {"DATE_TIME", "SOURCE_KEY", "DC_POWER", "AC_POWER"}
    required_wx = {"DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"}
    if missing := required_gen - set(generation.columns):
        raise ValueError(f"Üretim dosyasında eksik sütun(lar): {sorted(missing)}")
    if missing := required_wx - set(weather.columns):
        raise ValueError(f"Hava sensörü dosyasında eksik sütun(lar): {sorted(missing)}")

    gen = generation.assign(DATE_TIME=_parse_kaggle_datetime(generation["DATE_TIME"]))
    plant_power = gen.groupby("DATE_TIME").agg(ac_power_kw=("AC_POWER", "sum"), dc_power_kw=("DC_POWER", "sum"))

    # Bilinen veri sorunu: Plant 1'de DC_POWER, AC_POWER'ın ~10 katı kaydedilmiştir.
    daytime = plant_power["ac_power_kw"] > 0.05 * plant_power["ac_power_kw"].max()
    dc_ac = float((plant_power.loc[daytime, "dc_power_kw"] / plant_power.loc[daytime, "ac_power_kw"]).median())
    dc_scale_fixed = dc_ac > 5.0
    if dc_scale_fixed:
        plant_power["dc_power_kw"] /= 10.0
        logger.warning("DC_POWER ölçek hatası tespit edildi (medyan DC/AC = %.2f); DC değerleri 10'a bölündü.", dc_ac)

    wx = weather.assign(DATE_TIME=_parse_kaggle_datetime(weather["DATE_TIME"]))
    wx = wx.groupby("DATE_TIME").agg(
        shortwave_radiation=("IRRADIATION", "mean"),
        temperature_2m=("AMBIENT_TEMPERATURE", "mean"),
        module_temperature_c=("MODULE_TEMPERATURE", "mean"),
    )
    wx["shortwave_radiation"] = (wx["shortwave_radiation"] * 1000.0).clip(lower=0.0)  # kW/m² -> W/m²

    for frame in (plant_power, wx):
        frame.index = frame.index.tz_localize(timezone).tz_convert("UTC")
        frame.index.name = "ts"

    power_h = _to_hourly_mean(plant_power)
    wx_h = _to_hourly_mean(wx)
    power_h = power_h.join(wx_h[["module_temperature_c"]], how="left")

    weather_df = wx_h[["shortwave_radiation", "temperature_2m"]].reset_index().assign(data_source="kaggle")
    power_df = power_h.reset_index().assign(data_source="kaggle")
    meta = {
        "dc_ac_median_raw": round(dc_ac, 3),
        "dc_scale_fixed": dc_scale_fixed,
        "inverters": int(gen["SOURCE_KEY"].nunique()),
        "power_hours": len(power_df),
        "weather_hours": len(weather_df),
        "peak_ac_kw": float(power_df["ac_power_kw"].max()) if not power_df.empty else 0.0,
        "first_ts": power_df["ts"].min(),
        "last_ts": power_df["ts"].max(),
    }
    return weather_df, power_df, meta


def load_kaggle_solar_dataset(
    data_dir: str | Path = RAW_DATA_DIR / "kaggle",
    plant_number: int = 1,
    latitude: float = 22.0,
    longitude: float = 79.0,
    installed_capacity_mw: float | None = None,
    panel_tilt_deg: float = 20.0,
    overwrite: bool = False,
    validate: bool = True,
) -> dict[str, Any]:
    """Kaggle "Solar Power Generation Data" (Plant_N_*.csv) dosyalarını veritabanına aktarır.

    Veri seti santrallerin kesin konumunu paylaşmaz; varsayılan koordinatlar
    Hindistan'ın coğrafi merkezine yakın temsili bir noktadır. Kurulu güç
    verilmezse gözlenen tepe AC gücünün 1.1 katı (MW, 0.1 hassasiyet) alınır.
    CSV yalnızca bu aktarım sırasında okunur; modelleme veritabanından yapılır.
    """
    data_dir = Path(data_dir)
    gen_path = data_dir / f"Plant_{plant_number}_Generation_Data.csv"
    wx_path = data_dir / f"Plant_{plant_number}_Weather_Sensor_Data.csv"
    for path in (gen_path, wx_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} bulunamadı. Kaggle veri setini indirip {data_dir}/ altına çıkarın.")

    weather_df, power_df, meta = prepare_kaggle_hourly(pd.read_csv(gen_path), pd.read_csv(wx_path))
    capacity_mw = installed_capacity_mw or max(0.1, math.ceil(meta["peak_ac_kw"] * 1.1 / 100.0) / 10.0)
    power_df["capacity_factor"] = power_df["ac_power_kw"] / (capacity_mw * MW_TO_KW)

    db.init_schema()
    plant_id = db.upsert_plant(
        {
            "plant_code": f"kaggle_plant_{plant_number}",
            "name": f"Kaggle Solar Plant {plant_number} (Hindistan)",
            "location": "Hindistan (veri seti kesin konum paylaşmaz)",
            "latitude": latitude,
            "longitude": longitude,
            "elevation_m": None,
            "installed_capacity_mw": capacity_mw,
            "panel_tilt_deg": panel_tilt_deg,
            "panel_azimuth_deg": 180.0,
            "timezone": KAGGLE_TIMEZONE,
        }
    )
    summary = {
        "plant_code": f"kaggle_plant_{plant_number}",
        "plant_id": plant_id,
        "installed_capacity_mw": capacity_mw,
        "meta": meta,
        "weather_written": db.insert_weather(weather_df, plant_id, overwrite=overwrite),
        "power_written": db.insert_power(power_df, plant_id, overwrite=overwrite),
    }
    if validate:
        summary["quality"] = validate_plant_data(
            plant_id,
            required_weather_columns=("shortwave_radiation", "temperature_2m"),
            pr_range=None,
        )
        # Sensör ile inverter zaman damgaları tam örtüşmeyebilir: gece kontrolü uyarı düzeyinde.
        for check in summary["quality"]["checks"]:
            if check["check"].startswith("Gece üretimi"):
                check["critical"] = False
        summary["quality"]["passed"] = all(c["passed"] for c in summary["quality"]["checks"] if c["critical"])
    return summary


# =========================================================================== #
# Komut satırı
# =========================================================================== #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GES ETL: Open-Meteo + PV fiziksel modeli -> PostgreSQL")
    parser.add_argument("--plant", default=settings.default_plant_code, choices=sorted(PLANT_CATALOG),
                        help="Santral kodu (varsayılan: .env DEFAULT_PLANT)")
    parser.add_argument("--all-plants", action="store_true", help="Katalogdaki tüm santraller için çalıştır")
    parser.add_argument("--start", default=settings.etl_start_date, help="Başlangıç tarihi YYYY-MM-DD")
    parser.add_argument("--end", default=settings.etl_end_date, help="Bitiş tarihi YYYY-MM-DD (dahil)")
    parser.add_argument("--seed", type=int, default=settings.random_seed, help="Gürültü/arıza üreteci tohumu")
    parser.add_argument("--overwrite", action="store_true",
                        help="Mevcut satırları güncelle (ON CONFLICT DO UPDATE); varsayılan DO NOTHING")
    parser.add_argument("--skip-validation", action="store_true", help="Veri kalitesi doğrulamasını atla")
    parser.add_argument("--wait", type=float, default=30.0, metavar="SN", help="DB bağlantısı için bekleme süresi")
    kaggle = parser.add_argument_group("Kaggle Solar Power Generation (opsiyonel)")
    kaggle.add_argument("--kaggle-dir", type=Path, help="Plant_N_*.csv dosyalarının bulunduğu klasör")
    kaggle.add_argument("--kaggle-plant", type=int, choices=(1, 2), default=1)
    kaggle.add_argument("--kaggle-lat", type=float, default=22.0)
    kaggle.add_argument("--kaggle-lon", type=float, default=79.0)
    kaggle.add_argument("--kaggle-capacity-mw", type=float, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        db.wait_for_db(timeout_sec=args.wait)
        if args.kaggle_dir:
            summary = load_kaggle_solar_dataset(
                args.kaggle_dir, args.kaggle_plant, args.kaggle_lat, args.kaggle_lon,
                args.kaggle_capacity_mw, overwrite=args.overwrite, validate=not args.skip_validation,
            )
            print(f"\n=== Kaggle aktarımı: {summary['plant_code']} (plant_id={summary['plant_id']}, "
                  f"{summary['installed_capacity_mw']} MW) ===")
            print(f"Meta: {summary['meta']}")
            print(f"weather: {summary['weather_written']} satır, power: {summary['power_written']} satır yazıldı")
            ok = True
            if "quality" in summary:
                print_quality_report(summary["quality"])
                ok = summary["quality"]["passed"]
            return 0 if ok else 2

        codes = sorted(PLANT_CATALOG) if args.all_plants else [args.plant]
        params = PVSystemParams(random_seed=args.seed)
        all_ok = True
        for code in codes:
            summary = run_etl(code, args.start, args.end, params, overwrite=args.overwrite,
                              validate=not args.skip_validation)
            summary["overwrite"] = args.overwrite
            print_etl_summary(summary)
            if "quality" in summary:
                print_quality_report(summary["quality"])
                all_ok = all_ok and summary["quality"]["passed"]
        return 0 if all_ok else 2
    except (ConnectionError, RuntimeError, ValueError, FileNotFoundError, requests.RequestException) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
