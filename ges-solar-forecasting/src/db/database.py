"""PostgreSQL / TimescaleDB bağlantı katmanı ve CRUD yardımcıları.

Projenin tüm bileşenleri (ETL, öznitelik mühendisliği, modeller, Streamlit
arayüzü) veritabanıyla yalnızca bu modül üzerinden konuşur; hiçbir aşamada
CSV/Excel dosyasından doğrudan modelleme yapılmaz.

Komut satırı kullanımı (proje kökünden):
    python -m src.db.database --wait 60 --init --seed-plants --status
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg2
from psycopg2 import sql as pgsql
from psycopg2.extensions import AsIs, Boolean, Float, register_adapter
from psycopg2.extras import Json, execute_values
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.exc import SQLAlchemyError

from src.config import MW_TO_KW, PLANT_CATALOG, SCHEMA_PATH, PlantConfig, settings

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Sabitler
# --------------------------------------------------------------------------- #
CORE_TABLES: tuple[str, ...] = (
    "plants",
    "weather_measurements",
    "power_generation",
    "model_runs",
    "model_predictions",
    "evaluation_metrics",
    "feature_importances",
    "prediction_logs",
)
HYPERTABLES: tuple[str, ...] = ("weather_measurements", "power_generation", "model_predictions")

WEATHER_COLUMNS: tuple[str, ...] = (
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "temperature_2m",
    "relative_humidity",
    "cloud_cover",
    "wind_speed",
)
POWER_COLUMNS: tuple[str, ...] = (
    "ac_power_kw",
    "dc_power_kw",
    "capacity_factor",
    "poa_irradiance_wm2",
    "module_temperature_c",
)
SPLIT_TYPES: tuple[str, ...] = ("train", "val", "test")
IMPORTANCE_METHODS: tuple[str, ...] = ("shap", "gain", "permutation", "gradient")
LIVE_PREDICTION_MODES: tuple[str, ...] = ("manual", "forecast", "historical")
METRIC_COLUMNS: tuple[str, ...] = (
    "rmse",
    "mae",
    "r2",
    "nrmse",
    "smape",
    "daytime_mape",
    "mbe",
    "skill_score",
    "n_samples",
    "n_daytime_samples",
)

# Arayüzdeki zaman kümeleme seçenekleri: anahtar -> (TimescaleDB aralığı, date_trunc alanı)
BUCKET_OPTIONS: dict[str, tuple[str, str]] = {
    "hour": ("1 hour", "hour"),
    "day": ("1 day", "day"),
    "week": ("1 week", "week"),
    "month": ("1 month", "month"),
}

READONLY_FIRST_KEYWORDS = frozenset({"select", "with", "explain", "show", "table", "values"})

# numpy skalerlerinin psycopg2 tarafından doğrudan uyarlanabilmesi için.
for _np_int in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64):
    register_adapter(_np_int, AsIs)
register_adapter(np.float32, lambda value: Float(float(value)))
register_adapter(np.float64, lambda value: Float(float(value)))
register_adapter(np.bool_, lambda value: Boolean(bool(value)))


# --------------------------------------------------------------------------- #
# Bağlantı yönetimi
# --------------------------------------------------------------------------- #
def build_database_url() -> URL:
    """SQLAlchemy bağlantı URL'si (parola güvenli biçimde kodlanır).

    ``DATABASE_URL`` verilmişse (ör. Neon) o adres kullanılır; ``postgres://`` /
    ``postgresql://`` şemaları psycopg2 sürücüsüne çevrilir, ``sslmode=require`` gibi
    sorgu parametreleri korunur.
    """
    db = settings.db
    if db.url:
        return make_url(db.url).set(drivername="postgresql+psycopg2")
    return URL.create(
        drivername="postgresql+psycopg2",
        username=db.user,
        password=db.password,
        host=db.host,
        port=db.port,
        database=db.name,
    )


def _connect_args() -> dict[str, Any]:
    args: dict[str, Any] = {
        "connect_timeout": settings.db.connect_timeout,
        "application_name": "ges-solar-forecasting",
    }
    if not settings.db.url:
        # Yerel sunucu: saat dilimi bağlantı açılırken ayarlanır.
        # Bulut adreslerinde (ör. Neon havuzlu bağlantı) 'options' başlangıç parametresi
        # reddedilebildiği için saat dilimi bağlantı açıldıktan sonra ayarlanır (_set_session_timezone).
        args["options"] = f"-c timezone={settings.app_timezone}"
    return args


def _set_session_timezone(dbapi_conn: Any, *_: Any) -> None:
    """Yeni açılan bağlantıda oturum saat dilimini uygulama saat dilimine çeker."""
    with dbapi_conn.cursor() as cur:
        cur.execute("SELECT set_config('TimeZone', %s, false)", (settings.app_timezone,))
    dbapi_conn.commit()


def _raw_connect() -> Any:
    """Havuz dışı ham psycopg2 bağlantısı (şema kurulumu ve yedek yükleme için)."""
    db = settings.db
    if db.url:
        dsn = make_url(db.url).set(drivername="postgresql").render_as_string(hide_password=False)
        conn = psycopg2.connect(dsn, **_connect_args())
        _set_session_timezone(conn)
        return conn
    return psycopg2.connect(
        host=db.host,
        port=db.port,
        user=db.user,
        password=db.password,
        dbname=db.name,
        **_connect_args(),
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Süreç başına tek, havuzlu SQLAlchemy motoru."""
    engine = create_engine(
        build_database_url(),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        connect_args=_connect_args(),
    )
    if settings.db.url:
        event.listen(engine, "connect", _set_session_timezone)
    return engine


def dispose_engine() -> None:
    """Bağlantı havuzunu kapatır ve önbellekleri temizler."""
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_engine.cache_clear()
    timescale_enabled.cache_clear()


@contextmanager
def dbapi_connection() -> Iterator[Any]:
    """Havuzdan ham psycopg2 bağlantısı; başarıda commit, hatada rollback."""
    conn = get_engine().raw_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def check_connection() -> dict[str, Any]:
    """Bağlantı durumu, sunucu ve TimescaleDB sürümü ile gecikme süresi."""
    started = time.perf_counter()
    status: dict[str, Any] = {
        "ok": False,
        "host": settings.db.host,
        "port": settings.db.port,
        "database": settings.db.name,
        "server_version": None,
        "timescaledb_version": None,
        "latency_ms": None,
        "error": None,
    }
    try:
        with get_engine().connect() as conn:
            status["server_version"] = conn.execute(text("SHOW server_version")).scalar_one()
            status["timescaledb_version"] = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'")
            ).scalar_one_or_none()
        status["ok"] = True
    except SQLAlchemyError as exc:
        status["error"] = str(getattr(exc, "orig", exc)).strip().splitlines()[0]
    status["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
    return status


def wait_for_db(timeout_sec: float = 60.0, interval_sec: float = 2.0) -> dict[str, Any]:
    """Veritabanı bağlantı kabul edene kadar bekler (ör. ``docker compose up`` sonrası)."""
    deadline = time.monotonic() + timeout_sec
    status = check_connection()
    while not status["ok"] and time.monotonic() < deadline:
        logger.info("Veritabanı bekleniyor: %s", status["error"])
        time.sleep(interval_sec)
        status = check_connection()
    if not status["ok"]:
        raise ConnectionError(
            f"Veritabanına {timeout_sec:.0f} sn içinde bağlanılamadı "
            f"({settings.db.host}:{settings.db.port}/{settings.db.name}): {status['error']}"
        )
    return status


@lru_cache(maxsize=1)
def timescale_enabled() -> bool:
    """Bağlı veritabanında TimescaleDB eklentisi etkin mi?"""
    with get_engine().connect() as conn:
        return bool(
            conn.execute(
                text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb')")
            ).scalar_one()
        )


def init_schema(schema_path: Path | str = SCHEMA_PATH) -> list[str]:
    """``sql/schema.sql`` dosyasını uygular (idempotent). Sunucu bildirimlerini döndürür.

    Betik tek bir istekle gönderilir; PostgreSQL çok ifadeli basit sorguları tek
    transaction içinde çalıştırdığı için şema ya tamamen uygulanır ya hiç uygulanmaz.
    """
    sql_text = Path(schema_path).read_text(encoding="utf-8")
    if not settings.use_timescaledb:
        sql_text = "SET ges.skip_timescaledb = 'on';\n" + sql_text
    conn = _raw_connect()
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(sql_text)
        notices = [notice.strip() for notice in conn.notices]
    finally:
        conn.close()
    timescale_enabled.cache_clear()
    for notice in notices:
        # Tekrar çalıştırmadaki 'already exists, skipping' bildirimleri beklenen durumdur.
        logger.log(logging.DEBUG if "already" in notice else logging.INFO, notice)
    return notices


def restore_snapshot(path: Path | str) -> dict[str, int]:
    """``pg_dump --data-only`` yedeğini (``.sql`` veya ``.sql.gz``) ``psql`` gerektirmeden yükler.

    Hazır yedek (``data/ges_db_snapshot.sql.gz``) önce tüm tabloları boşaltır, sonra veriyi
    ve eğitim sonuçlarını yazar; bu yüzden hedef veritabanındaki mevcut veri silinir.
    Tamamı tek transaction'dır: hata olursa hiçbir şey değişmez. Tablo başına satır sayısı döner.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    copied: dict[str, int] = {}
    conn = _raw_connect()
    try:
        with conn.cursor() as cur, opener(path, "rt", encoding="utf-8") as fh:
            pending: list[str] = []
            for line in fh:
                stripped = line.strip()
                if not pending:
                    # Yorumlar ve psql meta-komutları (\restrict, \unrestrict) atlanır.
                    if not stripped or stripped.startswith("--") or stripped.startswith("\\"):
                        continue
                    if stripped.startswith("COPY ") and stripped.endswith("FROM stdin;"):
                        buffer = io.StringIO()
                        for data_line in fh:
                            if data_line.rstrip("\r\n") == "\\.":
                                break
                            buffer.write(data_line)
                        buffer.seek(0)
                        cur.copy_expert(stripped[:-1], buffer)
                        copied[stripped.split()[1]] = cur.rowcount
                        continue
                pending.append(line)
                if stripped.endswith(";"):
                    cur.execute("".join(pending))
                    pending.clear()
            if "".join(pending).strip():
                raise ValueError(f"Yedek dosyası yarım bir SQL ifadesiyle bitiyor: {path}")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    timescale_enabled.cache_clear()
    return copied


# --------------------------------------------------------------------------- #
# Genel sorgu yardımcıları
# --------------------------------------------------------------------------- #
def _localize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Zaman dilimli sütunları uygulama saat dilimine (APP_TIMEZONE) çevirir."""
    for column in df.columns:
        series = df[column]
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            df[column] = series.dt.tz_convert(settings.app_timezone)
        elif series.dtype == object and not series.empty:
            first = series.dropna().head(1)
            if not first.empty and isinstance(first.iloc[0], datetime) and first.iloc[0].tzinfo:
                df[column] = pd.to_datetime(series, utc=True).dt.tz_convert(settings.app_timezone)
    return df


def read_sql_df(query: str, params: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """SQLAlchemy ``text()`` sorgusunu (``:param`` stili) DataFrame olarak döndürür."""
    with get_engine().connect() as conn:
        df = pd.read_sql_query(text(query), conn, params=dict(params or {}))
    return _localize_timestamps(df)


def fetch_one(query: str, params: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    with get_engine().connect() as conn:
        row = conn.execute(text(query), dict(params or {})).mappings().first()
    return dict(row) if row is not None else None


def fetch_scalar(query: str, params: Mapping[str, Any] | None = None) -> Any:
    with get_engine().connect() as conn:
        return conn.execute(text(query), dict(params or {})).scalar()


def execute(query: str, params: Mapping[str, Any] | None = None) -> int:
    """Yazma sorgusu çalıştırır (transaction içinde); etkilenen satır sayısını döndürür."""
    with get_engine().begin() as conn:
        return conn.execute(text(query), dict(params or {})).rowcount


def _df_to_records(df: pd.DataFrame, columns: Sequence[str]) -> list[tuple[Any, ...]]:
    """DataFrame'i psycopg2'nin uyarlayabileceği Python demetlerine çevirir (NaN/NaT -> NULL)."""
    subset = df.loc[:, list(columns)]
    values = subset.astype(object).to_numpy()
    values[subset.isna().to_numpy()] = None
    records = []
    for row in values:
        records.append(tuple(Json(v) if isinstance(v, (dict, list)) else v for v in row))
    return records


def bulk_insert_df(
    df: pd.DataFrame,
    table: str,
    columns: Sequence[str] | None = None,
    conflict_columns: Sequence[str] | None = None,
    update_columns: Sequence[str] | None = None,
    page_size: int = 5000,
) -> int:
    """DataFrame'i ``execute_values`` ile toplu ekler.

    ``conflict_columns`` verilirse ``ON CONFLICT (...) DO NOTHING`` uygulanır ve işlem
    idempotent olur; ``update_columns`` da verilirse ``DO UPDATE`` (upsert) yapılır.
    Dönüş değeri gerçekten eklenen (veya güncellenen) satır sayısıdır.
    """
    if df is None or df.empty:
        return 0
    columns = list(columns or df.columns)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{table} için eksik sütun(lar): {missing}")

    query = pgsql.SQL("INSERT INTO {table} ({cols}) VALUES %s").format(
        table=pgsql.Identifier(table),
        cols=pgsql.SQL(", ").join(pgsql.Identifier(c) for c in columns),
    )
    if conflict_columns:
        target = pgsql.SQL(", ").join(pgsql.Identifier(c) for c in conflict_columns)
        if update_columns:
            assignments = pgsql.SQL(", ").join(
                pgsql.SQL("{col} = EXCLUDED.{col}").format(col=pgsql.Identifier(c)) for c in update_columns
            )
            query += pgsql.SQL(" ON CONFLICT ({target}) DO UPDATE SET {assignments}").format(
                target=target, assignments=assignments
            )
        else:
            query += pgsql.SQL(" ON CONFLICT ({target}) DO NOTHING").format(target=target)
    query += pgsql.SQL(" RETURNING 1")

    records = _df_to_records(df, columns)
    with dbapi_connection() as conn:
        with conn.cursor() as cur:
            returned = execute_values(cur, query.as_string(cur), records, page_size=page_size, fetch=True)
    return len(returned)


def run_readonly_query(query: str, max_rows: int = 1000, timeout_ms: int = 10_000) -> pd.DataFrame:
    """Kullanıcının yazdığı tek bir SELECT sorgusunu salt-okunur transaction'da çalıştırır.

    Koruma katmanları: tek ifade, izinli ilk anahtar kelime (SELECT/WITH/EXPLAIN/...),
    ``SET TRANSACTION READ ONLY``, ``statement_timeout`` ve her durumda ``ROLLBACK``.
    Yerel/akademik kullanım içindir; üretimde ayrı, yalnızca SELECT yetkili bir rol kullanılmalıdır.
    """
    statement = query.strip().rstrip(";").strip()
    if not statement:
        raise ValueError("Sorgu boş.")
    if ";" in statement:
        raise ValueError("Yalnızca tek bir SQL ifadesi çalıştırılabilir.")
    first_keyword = statement.split(None, 1)[0].lower()
    if first_keyword not in READONLY_FIRST_KEYWORDS:
        raise ValueError(
            "Yalnızca okuma sorgularına izin verilir: " + ", ".join(sorted(k.upper() for k in READONLY_FIRST_KEYWORDS))
        )

    conn = get_engine().raw_connection()
    try:
        conn.rollback()  # havuz kontrolünden kalan açık transaction'ı kapat
        with conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute("SELECT set_config('statement_timeout', %s, true)", (str(int(timeout_ms)),))
            cur.execute(statement)
            if cur.description is None:
                return pd.DataFrame()
            columns = [desc[0] for desc in cur.description]
            rows = cur.fetchmany(max_rows)
    finally:
        conn.rollback()
        conn.close()
    return _localize_timestamps(pd.DataFrame(rows, columns=columns))


def render_sql_preview(query: str, params: Mapping[str, Any] | None = None) -> str:
    """Arayüzde göstermek için ``:param`` yer tutucularını değerleriyle değiştirir.

    Yalnızca görüntüleme amaçlıdır; sorgular her zaman bağlı parametrelerle çalıştırılır.
    """
    rendered = query
    for key in sorted((params or {}).keys(), key=len, reverse=True):
        value = params[key]
        if value is None:
            literal = "NULL"
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            literal = str(value)
        elif isinstance(value, (list, tuple)):
            literal = "ARRAY[" + ", ".join(repr(v) if isinstance(v, str) else str(v) for v in value) + "]"
        elif isinstance(value, (datetime, pd.Timestamp)):
            literal = f"'{pd.Timestamp(value).isoformat()}'"
        else:
            literal = "'" + str(value).replace("'", "''") + "'"
        rendered = rendered.replace(f":{key}", literal)
    return rendered.strip()


# --------------------------------------------------------------------------- #
# Santraller
# --------------------------------------------------------------------------- #
def upsert_plant(plant: PlantConfig | Mapping[str, Any]) -> int:
    """Santrali ekler ya da (plant_code çakışmasında) günceller; ``plant_id`` döndürür."""
    data = asdict(plant) if is_dataclass(plant) else dict(plant)
    params = {
        "plant_code": data.get("plant_code") or data["code"],
        "name": data["name"],
        "location": data.get("location"),
        "latitude": float(data["latitude"]),
        "longitude": float(data["longitude"]),
        "elevation_m": data.get("elevation_m"),
        "installed_capacity_mw": float(data["installed_capacity_mw"]),
        "panel_tilt_deg": float(data.get("panel_tilt_deg", 30.0)),
        "panel_azimuth_deg": float(data.get("panel_azimuth_deg", 180.0)),
        "timezone": data.get("timezone") or settings.app_timezone,
    }
    query = text(
        """
        INSERT INTO plants (plant_code, name, location, latitude, longitude, elevation_m,
                            installed_capacity_mw, panel_tilt_deg, panel_azimuth_deg, timezone)
        VALUES (:plant_code, :name, :location, :latitude, :longitude, :elevation_m,
                :installed_capacity_mw, :panel_tilt_deg, :panel_azimuth_deg, :timezone)
        ON CONFLICT (plant_code) DO UPDATE SET
            name                  = EXCLUDED.name,
            location              = EXCLUDED.location,
            latitude              = EXCLUDED.latitude,
            longitude             = EXCLUDED.longitude,
            elevation_m           = EXCLUDED.elevation_m,
            installed_capacity_mw = EXCLUDED.installed_capacity_mw,
            panel_tilt_deg        = EXCLUDED.panel_tilt_deg,
            panel_azimuth_deg     = EXCLUDED.panel_azimuth_deg,
            timezone              = EXCLUDED.timezone,
            updated_at            = now()
        RETURNING plant_id
        """
    )
    with get_engine().begin() as conn:
        return int(conn.execute(query, params).scalar_one())


def get_plants() -> pd.DataFrame:
    return read_sql_df("SELECT * FROM plants ORDER BY plant_id")


def get_plant(plant_id: int | None = None, plant_code: str | None = None) -> dict[str, Any]:
    """Tek santral kaydı; ``plant_id`` veya ``plant_code`` ile."""
    if plant_id is None and plant_code is None:
        raise ValueError("plant_id veya plant_code verilmeli.")
    if plant_id is not None:
        row = fetch_one("SELECT * FROM plants WHERE plant_id = :pid", {"pid": int(plant_id)})
    else:
        row = fetch_one("SELECT * FROM plants WHERE plant_code = :code", {"code": plant_code})
    if row is None:
        raise LookupError(f"Santral bulunamadı (plant_id={plant_id}, plant_code={plant_code}).")
    return row


def get_plant_capacity_kw(plant_id: int) -> float:
    """Kurulu gücü kW cinsinden döndürür (nRMSE ve kapasite faktörü için tek dönüşüm noktası)."""
    return float(get_plant(plant_id=plant_id)["installed_capacity_mw"]) * MW_TO_KW


def seed_plant_catalog() -> dict[str, int]:
    """``config.PLANT_CATALOG`` içindeki tüm santralleri ``plants`` tablosuna yazar."""
    return {code: upsert_plant(plant) for code, plant in PLANT_CATALOG.items()}


# --------------------------------------------------------------------------- #
# Ham zaman serisi verisi
# --------------------------------------------------------------------------- #
def _with_plant_id(df: pd.DataFrame, plant_id: int | None) -> pd.DataFrame:
    if plant_id is None:
        if "plant_id" not in df.columns:
            raise ValueError("DataFrame'de plant_id sütunu yok ve plant_id parametresi verilmedi.")
        return df
    return df.assign(plant_id=int(plant_id))


def _insert_timeseries(
    df: pd.DataFrame, table: str, value_columns: Sequence[str], plant_id: int | None, overwrite: bool
) -> int:
    frame = _with_plant_id(df, plant_id)
    values = [c for c in (*value_columns, "data_source") if c in frame.columns]
    return bulk_insert_df(
        frame,
        table,
        ["ts", "plant_id", *values],
        conflict_columns=["plant_id", "ts"],
        update_columns=values if overwrite else None,
    )


def insert_weather(df: pd.DataFrame, plant_id: int | None = None, overwrite: bool = False) -> int:
    """Saatlik meteoroloji verisini yazar.

    Varsayılan ``ON CONFLICT DO NOTHING`` (idempotent); ``overwrite=True`` ise mevcut
    satırlar güncellenir (``DO UPDATE``).
    """
    return _insert_timeseries(df, "weather_measurements", WEATHER_COLUMNS, plant_id, overwrite)


def insert_power(df: pd.DataFrame, plant_id: int | None = None, overwrite: bool = False) -> int:
    """Saatlik üretim verisini yazar (``insert_weather`` ile aynı çakışma kuralları)."""
    return _insert_timeseries(df, "power_generation", POWER_COLUMNS, plant_id, overwrite)


def load_training_frame(
    plant_id: int,
    start: datetime | str | None = None,
    end: datetime | str | None = None,
) -> pd.DataFrame:
    """``v_training_dataset`` görünümünden kronolojik sıralı birleşik veri seti."""
    query = """
        SELECT *
        FROM v_training_dataset
        WHERE plant_id = :plant_id
          AND (CAST(:start AS timestamptz) IS NULL OR ts >= CAST(:start AS timestamptz))
          AND (CAST(:end   AS timestamptz) IS NULL OR ts <  CAST(:end   AS timestamptz))
        ORDER BY ts
    """
    return read_sql_df(query, {"plant_id": int(plant_id), "start": start, "end": end})


def get_data_coverage(plant_id: int | None = None) -> pd.DataFrame:
    """Meteoroloji ve üretim tabloları için ilk/son zaman damgası ve satır sayısı."""
    query = """
        SELECT 'weather_measurements' AS table_name, plant_id,
               MIN(ts) AS first_ts, MAX(ts) AS last_ts, COUNT(*) AS n_rows
        FROM weather_measurements
        WHERE CAST(:plant_id AS integer) IS NULL OR plant_id = CAST(:plant_id AS integer)
        GROUP BY plant_id
        UNION ALL
        SELECT 'power_generation', plant_id, MIN(ts), MAX(ts), COUNT(*)
        FROM power_generation
        WHERE CAST(:plant_id AS integer) IS NULL OR plant_id = CAST(:plant_id AS integer)
        GROUP BY plant_id
        ORDER BY table_name, plant_id
    """
    return read_sql_df(query, {"plant_id": plant_id})


# --------------------------------------------------------------------------- #
# Model koşuları, tahminler, metrikler, öznitelik önemleri
# --------------------------------------------------------------------------- #
def _split_bound(splits: Mapping[str, Any], key: str) -> Any:
    value = splits.get(key)
    return pd.Timestamp(value).to_pydatetime() if value is not None else None


def create_model_run(
    model_name: str,
    plant_id: int,
    hyperparameters: Mapping[str, Any] | None = None,
    splits: Mapping[str, Any] | None = None,
    feature_names: Sequence[str] | None = None,
    model_family: str | None = None,
    target_column: str = "ac_power_kw",
    notes: str | None = None,
) -> int:
    """``status='running'`` ile yeni bir koşu kaydı açar ve ``run_id`` döndürür.

    ``splits`` anahtarları: train_start, train_end, val_start, val_end, test_start,
    test_end (zaman damgaları) ve n_train, n_val, n_test (satır sayıları).
    """
    splits = dict(splits or {})
    params = {
        "model_name": model_name,
        "model_family": model_family,
        "plant_id": int(plant_id),
        "target_column": target_column,
        "hyperparameters_json": Json(dict(hyperparameters or {}), dumps=_json_dumps),
        "feature_names": Json(list(feature_names or [])),
        **{k: _split_bound(splits, k) for k in ("train_start", "train_end", "val_start", "val_end", "test_start", "test_end")},
        **{k: (int(splits[k]) if splits.get(k) is not None else None) for k in ("n_train", "n_val", "n_test")},
        "notes": notes,
    }
    query = text(
        """
        INSERT INTO model_runs (model_name, model_family, plant_id, target_column,
                                hyperparameters_json, feature_names,
                                train_start, train_end, val_start, val_end, test_start, test_end,
                                n_train, n_val, n_test, notes)
        VALUES (:model_name, :model_family, :plant_id, :target_column,
                :hyperparameters_json, :feature_names,
                :train_start, :train_end, :val_start, :val_end, :test_start, :test_end,
                :n_train, :n_val, :n_test, :notes)
        RETURNING run_id
        """
    )
    with get_engine().begin() as conn:
        return int(conn.execute(query, params).scalar_one())


def complete_model_run(
    run_id: int,
    training_duration_sec: float | None,
    status: str = "completed",
    artifact_path: str | Path | None = None,
    hyperparameters: Mapping[str, Any] | None = None,
    notes: str | None = None,
) -> None:
    """Koşuyu kapatır: süre, durum, model dosyası yolu ve (varsa) son hiperparametreler."""
    if status not in ("running", "completed", "failed"):
        raise ValueError(f"Geçersiz durum: {status}")
    query = text(
        """
        UPDATE model_runs SET
            training_duration_sec = :duration,
            status                = :status,
            artifact_path         = COALESCE(:artifact_path, artifact_path),
            hyperparameters_json  = COALESCE(:hyperparameters_json, hyperparameters_json),
            notes                 = COALESCE(:notes, notes)
        WHERE run_id = :run_id
        """
    )
    params = {
        "run_id": int(run_id),
        "duration": float(training_duration_sec) if training_duration_sec is not None else None,
        "status": status,
        "artifact_path": str(artifact_path) if artifact_path is not None else None,
        "hyperparameters_json": (
            Json(dict(hyperparameters), dumps=_json_dumps) if hyperparameters is not None else None
        ),
        "notes": notes,
    }
    with get_engine().begin() as conn:
        if conn.execute(query, params).rowcount != 1:
            raise LookupError(f"run_id={run_id} bulunamadı.")


def _json_dumps(obj: Any) -> str:
    """numpy türlerini de serileştirebilen JSON dönüştürücü."""

    def default(value: Any) -> Any:
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (datetime, pd.Timestamp)):
            return pd.Timestamp(value).isoformat()
        return str(value)

    return json.dumps(obj, default=default, ensure_ascii=False)


def insert_predictions(run_id: int, plant_id: int, df: pd.DataFrame, split_type: str | None = None) -> int:
    """Tahminleri yazar. ``df`` sütunları: ts, predicted_power_kw, [actual_power_kw], [split_type].

    ``residual_kw = actual_power_kw - predicted_power_kw`` burada hesaplanır.
    """
    if df.empty:
        return 0
    frame = df.copy()
    if split_type is not None:
        frame["split_type"] = split_type
    if "split_type" not in frame.columns:
        raise ValueError("split_type sütunu ya da parametresi gerekli.")
    invalid = set(frame["split_type"].unique()) - set(SPLIT_TYPES)
    if invalid:
        raise ValueError(f"Geçersiz split_type değer(ler)i: {invalid}")
    if "actual_power_kw" not in frame.columns:
        frame["actual_power_kw"] = np.nan
    frame["predicted_power_kw"] = frame["predicted_power_kw"].astype(float)
    frame["residual_kw"] = frame["actual_power_kw"].astype(float) - frame["predicted_power_kw"]
    frame["run_id"] = int(run_id)
    frame["plant_id"] = int(plant_id)
    columns = ["ts", "run_id", "plant_id", "split_type", "actual_power_kw", "predicted_power_kw", "residual_kw"]
    return bulk_insert_df(frame, "model_predictions", columns, conflict_columns=["run_id", "ts"])


def upsert_metrics(run_id: int, split_type: str, metrics: Mapping[str, Any]) -> None:
    """Bir koşunun bir veri bölümüne ait metriklerini ekler/günceller."""
    if split_type not in SPLIT_TYPES:
        raise ValueError(f"Geçersiz split_type: {split_type}")
    row = {"run_id": int(run_id), "split_type": split_type}
    for column in METRIC_COLUMNS:
        value = metrics.get(column)
        if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            row[column] = None
        elif column.startswith("n_"):
            row[column] = int(value)
        else:
            row[column] = float(value)
    bulk_insert_df(
        pd.DataFrame([row]),
        "evaluation_metrics",
        ["run_id", "split_type", *METRIC_COLUMNS],
        conflict_columns=["run_id", "split_type"],
        update_columns=list(METRIC_COLUMNS),
    )


def insert_feature_importances(
    run_id: int,
    importances: Mapping[str, float] | pd.Series | pd.DataFrame,
    method: str,
) -> int:
    """Öznitelik önemlerini (büyükten küçüğe sıralanıp sıra numarasıyla) upsert eder.

    ``importances``: {öznitelik: skor} sözlüğü, Series ya da
    ``feature_name, importance_score[, importance_std]`` sütunlu DataFrame.
    """
    if method not in IMPORTANCE_METHODS:
        raise ValueError(f"Geçersiz yöntem: {method}. Geçerli: {IMPORTANCE_METHODS}")
    if isinstance(importances, pd.DataFrame):
        frame = importances.copy()
    else:
        series = pd.Series(importances, dtype=float)
        frame = pd.DataFrame({"feature_name": series.index.astype(str), "importance_score": series.to_numpy()})
    if "importance_std" not in frame.columns:
        frame["importance_std"] = np.nan
    frame = frame.sort_values("importance_score", ascending=False, key=np.abs).reset_index(drop=True)
    frame["importance_rank"] = np.arange(1, len(frame) + 1)
    frame["run_id"] = int(run_id)
    frame["method"] = method
    columns = ["run_id", "feature_name", "method", "importance_score", "importance_std", "importance_rank"]
    return bulk_insert_df(
        frame,
        "feature_importances",
        columns,
        conflict_columns=["run_id", "method", "feature_name"],
        update_columns=["importance_score", "importance_std", "importance_rank"],
    )


def delete_model_run(run_id: int) -> int:
    """Koşuyu ve (CASCADE ile) tüm tahmin, metrik ve önem kayıtlarını siler."""
    return execute("DELETE FROM model_runs WHERE run_id = :run_id", {"run_id": int(run_id)})


def get_model_runs(plant_id: int | None = None, status: str | None = None) -> pd.DataFrame:
    query = """
        SELECT *
        FROM model_runs
        WHERE (CAST(:plant_id AS integer) IS NULL OR plant_id = CAST(:plant_id AS integer))
          AND (CAST(:status AS text) IS NULL OR status = CAST(:status AS text))
        ORDER BY created_at DESC, run_id DESC
    """
    return read_sql_df(query, {"plant_id": plant_id, "status": status})


def get_leaderboard(split_type: str = "test", plant_id: int | None = None, latest_only: bool = True) -> pd.DataFrame:
    """``v_model_leaderboard`` görünümünden model karşılaştırma tablosu (RMSE'ye göre sıralı)."""
    query = """
        SELECT *
        FROM v_model_leaderboard
        WHERE split_type = :split_type
          AND (CAST(:plant_id AS integer) IS NULL OR plant_id = CAST(:plant_id AS integer))
          AND (NOT :latest_only OR recency_rank = 1)
        ORDER BY rmse ASC NULLS LAST, created_at DESC
    """
    return read_sql_df(query, {"split_type": split_type, "plant_id": plant_id, "latest_only": bool(latest_only)})


def get_predictions(
    run_ids: Sequence[int],
    start: datetime | str | None = None,
    end: datetime | str | None = None,
    split_type: str | None = None,
) -> pd.DataFrame:
    """Seçilen koşuların tahminleri, model adıyla birlikte."""
    if not run_ids:
        return pd.DataFrame()
    query = """
        SELECT p.ts, p.run_id, r.model_name, p.plant_id, p.split_type,
               p.actual_power_kw, p.predicted_power_kw, p.residual_kw
        FROM model_predictions AS p
        JOIN model_runs        AS r ON r.run_id = p.run_id
        WHERE p.run_id = ANY(:run_ids)
          AND (CAST(:start AS timestamptz) IS NULL OR p.ts >= CAST(:start AS timestamptz))
          AND (CAST(:end   AS timestamptz) IS NULL OR p.ts <  CAST(:end   AS timestamptz))
          AND (CAST(:split_type AS text) IS NULL OR p.split_type = CAST(:split_type AS text))
        ORDER BY p.ts, r.model_name
    """
    return read_sql_df(
        query,
        {"run_ids": [int(r) for r in run_ids], "start": start, "end": end, "split_type": split_type},
    )


def get_feature_importances(run_id: int | None = None, method: str | None = None) -> pd.DataFrame:
    query = """
        SELECT f.run_id, r.model_name, f.method, f.feature_name,
               f.importance_score, f.importance_std, f.importance_rank, f.created_at
        FROM feature_importances AS f
        JOIN model_runs          AS r ON r.run_id = f.run_id
        WHERE (CAST(:run_id AS integer) IS NULL OR f.run_id = CAST(:run_id AS integer))
          AND (CAST(:method AS text) IS NULL OR f.method = CAST(:method AS text))
        ORDER BY f.run_id, f.method, f.importance_rank
    """
    return read_sql_df(query, {"run_id": run_id, "method": method})


# --------------------------------------------------------------------------- #
# Canlı tahmin günlüğü
# --------------------------------------------------------------------------- #
def log_live_prediction(
    plant_id: int,
    target_ts: datetime | str,
    model_name: str,
    predicted_power_kw: float,
    input_features: Mapping[str, Any],
    mode: str = "manual",
    run_id: int | None = None,
    note: str | None = None,
) -> int:
    """Arayüzden alınan tahmini ``prediction_logs`` tablosuna yazar; ``log_id`` döndürür."""
    if mode not in LIVE_PREDICTION_MODES:
        raise ValueError(f"Geçersiz mod: {mode}")
    query = text(
        """
        INSERT INTO prediction_logs (target_ts, plant_id, run_id, model_name, mode,
                                     input_features, predicted_power_kw, note)
        VALUES (:target_ts, :plant_id, :run_id, :model_name, :mode,
                :input_features, :predicted_power_kw, :note)
        RETURNING log_id
        """
    )
    params = {
        "target_ts": pd.Timestamp(target_ts).to_pydatetime(),
        "plant_id": int(plant_id),
        "run_id": int(run_id) if run_id is not None else None,
        "model_name": model_name,
        "mode": mode,
        "input_features": Json(dict(input_features), dumps=_json_dumps),
        "predicted_power_kw": max(0.0, float(predicted_power_kw)),
        "note": note,
    }
    with get_engine().begin() as conn:
        return int(conn.execute(query, params).scalar_one())


def get_prediction_logs(plant_id: int | None = None, limit: int = 100) -> pd.DataFrame:
    query = """
        SELECT log_id, requested_at, target_ts, plant_id, run_id, model_name, mode,
               predicted_power_kw, input_features, note
        FROM prediction_logs
        WHERE CAST(:plant_id AS integer) IS NULL OR plant_id = CAST(:plant_id AS integer)
        ORDER BY requested_at DESC, log_id DESC
        LIMIT :limit
    """
    return read_sql_df(query, {"plant_id": plant_id, "limit": int(limit)})


# --------------------------------------------------------------------------- #
# Veritabanı gezgini ve zaman kümeleme (time_bucket)
# --------------------------------------------------------------------------- #
def table_row_counts() -> pd.DataFrame:
    """Çekirdek tabloların satır sayısı, hypertable durumu ve chunk sayısı."""
    chunks: dict[str, int] = {}
    rows = []
    with get_engine().connect() as conn:
        if timescale_enabled():
            for name, n_chunks in conn.execute(
                text("SELECT hypertable_name, num_chunks FROM timescaledb_information.hypertables")
            ):
                chunks[name] = int(n_chunks)
        for table in CORE_TABLES:
            exists = conn.execute(text("SELECT to_regclass(:t) IS NOT NULL"), {"t": f"public.{table}"}).scalar_one()
            count = conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar_one() if exists else None
            rows.append(
                {
                    "table_name": table,
                    "row_count": count,
                    "is_hypertable": table in chunks,
                    "num_chunks": chunks.get(table),
                }
            )
    return pd.DataFrame(rows)


def build_bucket_query(
    bucket: str,
    plant_id: int,
    start: datetime | str,
    end: datetime | str,
) -> tuple[str, dict[str, Any]]:
    """Üretim + ışınım için zaman kümeleme sorgusu ve parametreleri.

    TimescaleDB etkinse ``time_bucket(interval, ts, timezone)``, değilse eşdeğer
    ``date_trunc(field, ts, timezone)`` kullanılır. Saatlik veride:
    enerji (MWh) = Σ kW / 1000, ışınım (kWh/m²) = Σ W/m² / 1000.
    """
    if bucket not in BUCKET_OPTIONS:
        raise ValueError(f"Geçersiz kümeleme: {bucket}. Geçerli: {list(BUCKET_OPTIONS)}")
    interval, trunc_field = BUCKET_OPTIONS[bucket]
    if timescale_enabled():
        bucket_expr = "time_bucket(CAST(:bucket_width AS interval), p.ts, CAST(:tz AS text))"
        params: dict[str, Any] = {"bucket_width": interval}
    else:
        bucket_expr = "date_trunc(CAST(:trunc_field AS text), p.ts, CAST(:tz AS text))"
        params = {"trunc_field": trunc_field}
    query = f"""
SELECT {bucket_expr} AS bucket,
       SUM(p.ac_power_kw) / 1000.0             AS energy_mwh,
       AVG(p.ac_power_kw)                      AS avg_power_kw,
       MAX(p.ac_power_kw)                      AS peak_power_kw,
       AVG(p.capacity_factor) * 100.0          AS avg_capacity_factor_pct,
       SUM(w.shortwave_radiation) / 1000.0     AS irradiation_kwh_m2,
       AVG(w.shortwave_radiation)              AS avg_ghi_wm2,
       AVG(w.temperature_2m)                   AS avg_temperature_c,
       AVG(w.cloud_cover)                      AS avg_cloud_cover_pct,
       COUNT(*)                                AS n_hours
FROM power_generation     AS p
JOIN weather_measurements AS w
  ON w.plant_id = p.plant_id
 AND w.ts       = p.ts
WHERE p.plant_id = :plant_id
  AND p.ts >= :start
  AND p.ts <  :end
GROUP BY bucket
ORDER BY bucket"""
    params.update(
        {
            "tz": settings.app_timezone,
            "plant_id": int(plant_id),
            "start": pd.Timestamp(start).to_pydatetime(),
            "end": pd.Timestamp(end).to_pydatetime(),
        }
    )
    return query.strip(), params


def get_bucketed_series(
    bucket: str,
    plant_id: int,
    start: datetime | str,
    end: datetime | str,
) -> tuple[pd.DataFrame, str]:
    """Zaman kümelenmiş üretim/ışınım serisi ve arayüzde gösterilecek SQL metni."""
    query, params = build_bucket_query(bucket, plant_id, start, end)
    return read_sql_df(query, params), render_sql_preview(query, params)


# --------------------------------------------------------------------------- #
# Komut satırı
# --------------------------------------------------------------------------- #
def _print_status() -> None:
    status = check_connection()
    if not status["ok"]:
        print(f"[HATA] Bağlantı kurulamadı: {status['error']}")
        return
    ts_info = status["timescaledb_version"] or "yok (düz PostgreSQL modu)"
    print(
        f"[OK] {status['host']}:{status['port']}/{status['database']} | "
        f"PostgreSQL {status['server_version']} | TimescaleDB {ts_info} | {status['latency_ms']} ms | "
        f"ayar kaynağı: {settings.db.source}"
    )
    print(table_row_counts().to_string(index=False))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GES veritabanı yönetim aracı")
    parser.add_argument("--wait", type=float, default=0.0, metavar="SN",
                        help="Bağlantı kurulana kadar en fazla SN saniye bekle")
    parser.add_argument("--init", action="store_true", help="sql/schema.sql dosyasını uygula (idempotent)")
    parser.add_argument("--seed-plants", action="store_true",
                        help="config.PLANT_CATALOG santrallerini plants tablosuna yaz")
    parser.add_argument("--restore", type=Path, metavar="YEDEK",
                        help="Hazır yedeği yükle (ör. data/ges_db_snapshot.sql.gz); mevcut veriyi SİLER ve yerine yazar")
    parser.add_argument("--status", action="store_true", help="Bağlantı ve tablo durumunu göster")
    args = parser.parse_args(argv)

    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not (args.init or args.seed_plants or args.restore or args.status):
        args.status = True

    try:
        if args.wait > 0:
            wait_for_db(timeout_sec=args.wait)
        if args.init:
            init_schema()
            mode = "TimescaleDB" if timescale_enabled() else "düz PostgreSQL"
            print(f"[OK] Şema uygulandı ({mode} modu).")
        if args.seed_plants:
            ids = seed_plant_catalog()
            print("[OK] Santraller: " + ", ".join(f"{code}={pid}" for code, pid in ids.items()))
        if args.restore:
            print(f"Yedek yükleniyor: {args.restore} (internet hızına göre 1-2 dakika sürebilir)…")
            copied = restore_snapshot(args.restore)
            print(f"[OK] Yedek yüklendi: {sum(copied.values()):,} satır, {len(copied)} tablo.")
        if args.status:
            _print_status()
    except (ConnectionError, SQLAlchemyError, psycopg2.Error, OSError, ValueError) as exc:
        print(f"[HATA] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
