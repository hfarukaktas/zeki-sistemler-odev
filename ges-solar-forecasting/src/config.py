"""Proje genel yapılandırması.

Tüm ayarlar ortam değişkenlerinden ya da proje kökündeki ``.env`` dosyasından
okunur (bkz. ``.env.example``). Diğer modüller ayarlara yalnızca buradaki
``settings`` nesnesi ve sabitler üzerinden erişir.

Veritabanı bağlantısı şu öncelikle belirlenir:
1. Streamlit içinde çalışılıyorsa ``st.secrets["DATABASE_URL"]`` (Streamlit Community Cloud),
2. ``DATABASE_URL`` ortam değişkeni (ör. Neon: ``postgresql://...?sslmode=require``),
3. ``POSTGRES_HOST`` / ``POSTGRES_PORT`` / ... değişkenleri (yerel kurulum, varsayılan).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy.engine import make_url

# --------------------------------------------------------------------------- #
# Dizinler
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

SQL_DIR = PROJECT_ROOT / "sql"
SCHEMA_PATH = SQL_DIR / "schema.sql"
SAMPLE_QUERIES_PATH = SQL_DIR / "sample_queries.sql"
DOCS_DIR = PROJECT_ROOT / "docs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
SHAP_DIR = ARTIFACTS_DIR / "shap"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

# --------------------------------------------------------------------------- #
# Fiziksel / deneysel sabitler
# --------------------------------------------------------------------------- #
MW_TO_KW = 1000.0  # Kurulu güç MW, üretim kW olarak saklanır.

# Kronolojik bölme oranları (Train / Validation / Test) — karıştırma YOK.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Değerlendirme: gündüz saati = gerçek üretim > kurulu gücün %5'i (MAPE/sMAPE için).
DAYTIME_THRESHOLD_RATIO = 0.05
# LSTM/GRU giriş penceresi: geçmiş 24 saat -> 1 saat ileri.
SEQUENCE_WINDOW_HOURS = 24

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} ortam değişkeni tam sayı olmalı, alınan değer: {raw!r}") from exc


def _env_date(name: str, default: str) -> str:
    value = _env_str(name, default)
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} ortam değişkeni YYYY-MM-DD biçiminde olmalı, alınan değer: {value!r}") from exc
    return value


# --------------------------------------------------------------------------- #
# Santral kataloğu
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PlantConfig:
    """Bir GES'in statik meta verisi (``plants`` tablosunun bir satırı).

    ``panel_azimuth_deg`` kuzeyden saat yönünde ölçülür: 180° = tam güney.
    """

    code: str
    name: str
    location: str
    latitude: float
    longitude: float
    elevation_m: float
    installed_capacity_mw: float
    panel_tilt_deg: float
    panel_azimuth_deg: float = 180.0
    timezone: str = "Europe/Istanbul"

    @property
    def installed_capacity_kw(self) -> float:
        return self.installed_capacity_mw * MW_TO_KW


PLANT_CATALOG: dict[str, PlantConfig] = {
    # Konya Karapınar YEKA GES (Kalyon): Faz-1 + Faz-2 toplam ~1350 MWp.
    # Koordinatlar yaklaşıktır (~37°45'K, 33°33'D); hava verisi bu noktadan çekilir.
    "karapinar": PlantConfig(
        code="karapinar",
        name="Konya Karapınar YEKA GES",
        location="Karapınar, Konya",
        latitude=37.7500,
        longitude=33.5500,
        elevation_m=1000.0,
        installed_capacity_mw=1350.0,
        panel_tilt_deg=30.0,
    ),
    # Alternatif Türkiye lokasyonları (temsili örnek sahalar).
    "ankara_polatli": PlantConfig(
        code="ankara_polatli",
        name="Ankara Polatlı Örnek GES",
        location="Polatlı, Ankara",
        latitude=39.5800,
        longitude=32.1500,
        elevation_m=880.0,
        installed_capacity_mw=50.0,
        panel_tilt_deg=32.0,
    ),
    "antalya": PlantConfig(
        code="antalya",
        name="Antalya Örnek GES",
        location="Aksu, Antalya",
        latitude=36.9500,
        longitude=30.8500,
        elevation_m=60.0,
        installed_capacity_mw=50.0,
        panel_tilt_deg=28.0,
    ),
    "sanliurfa": PlantConfig(
        code="sanliurfa",
        name="Şanlıurfa Örnek GES",
        location="Harran Ovası, Şanlıurfa",
        latitude=37.1600,
        longitude=38.7900,
        elevation_m=520.0,
        installed_capacity_mw=50.0,
        panel_tilt_deg=30.0,
    ),
}


# --------------------------------------------------------------------------- #
# Ayarlar
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatabaseSettings:
    host: str
    port: int
    user: str
    password: str
    name: str
    connect_timeout: int
    # Tek satırlık bağlantı adresi (DATABASE_URL). Doluysa host/port/user/name bu adresten
    # türetilir ve sslmode gibi sorgu parametreleri olduğu gibi sürücüye iletilir.
    url: str | None = None
    source: str = "POSTGRES_*"  # "st.secrets" | "DATABASE_URL" | "POSTGRES_*"


@dataclass(frozen=True)
class Settings:
    db: DatabaseSettings
    app_timezone: str
    log_level: str
    random_seed: int
    default_plant_code: str
    etl_start_date: str
    etl_end_date: str
    use_timescaledb: bool = True  # USE_TIMESCALEDB=0: şema TimescaleDB'yi hiç etkinleştirmez

    @property
    def default_plant(self) -> PlantConfig:
        return PLANT_CATALOG[self.default_plant_code]


def _streamlit_secret(name: str) -> str | None:
    """Streamlit uygulaması içinde çalışılıyorsa ``st.secrets[name]`` değerini döndürür.

    Komut satırı araçları (ETL, eğitim, ``src.db.database``) Streamlit'i yüklemez; bu
    durumda ve ``secrets.toml`` hiç yoksa ``None`` döner, yerel ayarlar kullanılır.
    """
    if "streamlit" not in sys.modules:
        return None
    try:
        import streamlit as st

        value = st.secrets.get(name)
    except Exception:  # secrets.toml yok ya da okunamadı: yerel ayarlara geri dön
        return None
    return str(value).strip() if value else None


def _database_url() -> tuple[str | None, str]:
    """Tek satırlık bağlantı adresini ve kaynağını döndürür (yoksa ``None``)."""
    secret = _streamlit_secret("DATABASE_URL")
    if secret:
        return secret, "st.secrets"
    env_value = os.getenv("DATABASE_URL")
    if env_value and env_value.strip():
        return env_value.strip(), "DATABASE_URL"
    return None, "POSTGRES_*"


def _database_settings() -> DatabaseSettings:
    url, source = _database_url()
    if url is None:
        return DatabaseSettings(
            host=_env_str("POSTGRES_HOST", "localhost"),
            port=_env_int("POSTGRES_PORT", 5432),
            user=_env_str("POSTGRES_USER", "ges_user"),
            password=_env_str("POSTGRES_PASSWORD", "ges_password"),
            name=_env_str("POSTGRES_DB", "ges_db"),
            connect_timeout=_env_int("POSTGRES_CONNECT_TIMEOUT", 5),
        )
    try:
        parsed = make_url(url)
    except Exception as exc:
        raise ValueError(f"DATABASE_URL okunamadı ({source}): adres 'postgresql://kullanici:parola@sunucu/veritabani' "
                         "biçiminde olmalı.") from exc
    if not parsed.drivername.startswith("postgres"):
        raise ValueError(f"DATABASE_URL bir PostgreSQL adresi olmalı ({source}), alınan şema: {parsed.drivername!r}")
    return DatabaseSettings(
        host=parsed.host or "localhost",
        port=parsed.port or 5432,
        user=parsed.username or "",
        password=parsed.password or "",
        name=parsed.database or "",
        # Bulut veritabanları (ör. Neon) boştayken uykuya geçer; ilk bağlantı birkaç saniye sürebilir.
        connect_timeout=_env_int("POSTGRES_CONNECT_TIMEOUT", 15),
        url=url,
        source=source,
    )


def load_settings() -> Settings:
    """Ortam değişkenlerinden ``Settings`` nesnesi üretir ve doğrular."""
    default_plant_code = _env_str("DEFAULT_PLANT", "karapinar")
    if default_plant_code not in PLANT_CATALOG:
        raise ValueError(
            f"DEFAULT_PLANT={default_plant_code!r} tanımlı değil. "
            f"Geçerli değerler: {', '.join(PLANT_CATALOG)}"
        )

    etl_start = _env_date("ETL_START_DATE", "2024-01-01")
    etl_end = _env_date("ETL_END_DATE", "2025-12-31")
    if date.fromisoformat(etl_end) <= date.fromisoformat(etl_start):
        raise ValueError("ETL_END_DATE, ETL_START_DATE'ten sonra olmalı.")

    return Settings(
        db=_database_settings(),
        app_timezone=_env_str("APP_TIMEZONE", "Europe/Istanbul"),
        log_level=_env_str("LOG_LEVEL", "INFO").upper(),
        random_seed=_env_int("RANDOM_SEED", 42),
        default_plant_code=default_plant_code,
        etl_start_date=etl_start,
        etl_end_date=etl_end,
        use_timescaledb=_env_str("USE_TIMESCALEDB", "1").lower() not in {"0", "false", "no", "off", "hayir", "hayır"},
    )


settings = load_settings()
