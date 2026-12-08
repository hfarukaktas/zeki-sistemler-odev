"""GES Kısa Dönemli (Saatlik) Enerji Üretim Tahmini — Streamlit arayüzü.

Çalıştırma (proje kökünden):
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# torch'tan ÖNCE yüklenmeli: macOS'te OpenMP (libomp) çakışmasına karşı koruma (bkz. src/__init__.py).
import src  # noqa: E402,F401

from datetime import datetime, time, timedelta  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.config import FIGURES_DIR, MW_TO_KW, settings  # noqa: E402
from src.db import database as db  # noqa: E402
from src.models import inference  # noqa: E402

st.set_page_config(page_title="GES Üretim Tahmini", page_icon="☀️", layout="wide")

BUCKETS = {"Saatlik": "hour", "Günlük": "day", "Haftalık": "week", "Aylık": "month"}
SPLITS = {"Test": "test", "Validation": "val"}
WEATHER_INPUTS = [  # sütun, etiket, min, maks, adım
    ("shortwave_radiation", "GHI – toplam ışınım (W/m²)", 0.0, 1400.0, 10.0),
    ("direct_normal_irradiance", "DNI – doğrudan ışınım (W/m²)", 0.0, 1100.0, 10.0),
    ("diffuse_radiation", "DHI – yaygın ışınım (W/m²)", 0.0, 800.0, 10.0),
    ("temperature_2m", "Sıcaklık (°C)", -30.0, 50.0, 0.5),
    ("relative_humidity", "Bağıl nem (%)", 0.0, 100.0, 1.0),
    ("cloud_cover", "Bulutluluk (%)", 0.0, 100.0, 1.0),
    ("wind_speed", "Rüzgâr hızı (m/s)", 0.0, 40.0, 0.5),
]
METHOD_LABELS = {
    "shap": "SHAP — ortalama |SHAP| (MW)",
    "gain": "XGBoost kazancı (pay)",
    "permutation": "Permütasyon önemi — RMSE artışı (MW)",
    "gradient": "Gradyan duyarlılığı",
}


# --------------------------------------------------------------------------- #
# Önbellekli veri erişimi
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=30, show_spinner=False)
def get_status() -> dict:
    return db.check_connection()


@st.cache_data(ttl=60, show_spinner=False)
def get_plants() -> pd.DataFrame:
    plants = db.get_plants()
    coverage = db.get_data_coverage()
    with_data = coverage.loc[coverage["table_name"] == "power_generation", "plant_id"]
    return plants[plants["plant_id"].isin(with_data)].reset_index(drop=True)


@st.cache_data(ttl=60, show_spinner=False)
def get_row_counts() -> pd.DataFrame:
    return db.table_row_counts()


@st.cache_data(ttl=60, show_spinner=False)
def get_bounds(plant_id: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return inference.data_bounds(plant_id)


@st.cache_data(ttl=60, show_spinner=False)
def get_bucketed(bucket: str, plant_id: int, start: datetime, end: datetime) -> tuple[pd.DataFrame, str]:
    return db.get_bucketed_series(bucket, plant_id, start, end)


@st.cache_data(ttl=60, show_spinner="Model metrikleri yükleniyor…")
def get_comparison(plant_id: int, split: str, capacity_kw: float) -> pd.DataFrame:
    return inference.comparison_table(plant_id, split, capacity_kw)


@st.cache_data(ttl=60, show_spinner=False)
def get_predictions(run_ids: tuple[int, ...], start: datetime, end: datetime) -> pd.DataFrame:
    return db.get_predictions(list(run_ids), start, end)


@st.cache_data(ttl=60, show_spinner=False)
def get_importances(run_ids: tuple[int, ...]) -> pd.DataFrame:
    importances = db.get_feature_importances()
    return importances[importances["run_id"].isin(run_ids)]


@st.cache_data(ttl=300, show_spinner=False)
def get_history(plant_id: int, target_iso: str) -> inference.HistoryContext:
    return inference.load_history(plant_id, pd.Timestamp(target_iso))


@st.cache_resource(show_spinner="Model yükleniyor…")
def get_model(plant_code: str, model_name: str) -> inference.LoadedModel:
    return inference.load_model(plant_code, model_name)


# --------------------------------------------------------------------------- #
# Yardımcılar
# --------------------------------------------------------------------------- #
def format_comparison(table: pd.DataFrame) -> pd.DataFrame:
    """Karşılaştırma tablosunu MW birimli, Türkçe başlıklı görünüme çevirir."""
    return pd.DataFrame(
        {
            "Model": table["model_name"],
            "Tür": table["kind"].map({"model": "Model", "referans": "Referans"}),
            "RMSE (MW)": table["rmse"] / MW_TO_KW,
            "MAE (MW)": table["mae"] / MW_TO_KW,
            "R²": table["r2"],
            "nRMSE (%)": table["nrmse"],
            "MBE (MW)": table["mbe"] / MW_TO_KW,
            "sMAPE (%)": table["smape"],
            "Gündüz MAPE (%)": table["daytime_mape"],
            "Skill (24s)": table["skill_score"],
            "Eğitim süresi (sn)": table.get("training_duration_sec"),
        }
    ).sort_values(["Tür", "RMSE (MW)"]).reset_index(drop=True)


def date_range_input(label: str, default: tuple, lo, hi, key: str) -> tuple[datetime, datetime] | None:
    """Seçilen gün aralığını [başlangıç 00:00, bitiş+1 gün 00:00) olarak döndürür."""
    value = st.date_input(label, value=default, min_value=lo, max_value=hi, key=key, format="DD.MM.YYYY")
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        st.info("Lütfen başlangıç ve bitiş tarihlerini seçin.")
        return None
    return datetime.combine(value[0], time()), datetime.combine(value[1], time()) + timedelta(days=1)


def show_chart(fig: go.Figure) -> None:
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
# Sekme 1: Genel Bakış & Veritabanı Gezgini
# --------------------------------------------------------------------------- #
def render_overview(plant: pd.Series, status: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Veritabanı", "Bağlı")
    c2.metric("PostgreSQL", status["server_version"])
    c3.metric("TimescaleDB", status["timescaledb_version"] or "Yok")
    c4.metric("Gecikme", f"{status['latency_ms']} ms")
    if not status["timescaledb_version"]:
        st.caption("TimescaleDB eklentisi bulunamadı; zaman kümeleme `date_trunc` ile yapılıyor.")

    st.subheader("Tablolar")
    counts = get_row_counts().rename(columns={"table_name": "Tablo", "row_count": "Satır sayısı",
                                              "is_hypertable": "Hypertable", "num_chunks": "Chunk"})
    st.dataframe(counts, hide_index=True, use_container_width=True)

    st.subheader("Üretim ve ışınım")
    first_ts, last_ts = get_bounds(int(plant["plant_id"]))
    left, right = st.columns([2, 1])
    with left:
        default = (max(first_ts.date(), (last_ts - timedelta(days=13)).date()), last_ts.date())
        window = date_range_input("Tarih aralığı", default, first_ts.date(), last_ts.date(), "overview_range")
    bucket_label = right.radio("Zaman kümeleme", list(BUCKETS), index=1, horizontal=True, key="overview_bucket")
    if window is None:
        return
    series, sql_text = get_bucketed(BUCKETS[bucket_label], int(plant["plant_id"]), *window)
    if series.empty:
        st.warning("Seçilen aralıkta veri yok.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Toplam üretim", f"{series['energy_mwh'].sum():,.0f} MWh")
    k2.metric("Tepe güç", f"{series['peak_power_kw'].max() / MW_TO_KW:,.0f} MW")
    k3.metric("Toplam ışınım (GHI)", f"{series['irradiation_kwh_m2'].sum():,.0f} kWh/m²")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if BUCKETS[bucket_label] == "hour":
        fig.add_trace(go.Scatter(x=series["bucket"], y=series["avg_power_kw"] / MW_TO_KW, name="AC güç (MW)",
                                 fill="tozeroy"), secondary_y=False)
        fig.add_trace(go.Scatter(x=series["bucket"], y=series["avg_ghi_wm2"], name="GHI (W/m²)"), secondary_y=True)
        fig.update_yaxes(title_text="Güç (MW)", secondary_y=False)
        fig.update_yaxes(title_text="Işınım (W/m²)", secondary_y=True)
    else:
        fig.add_trace(go.Bar(x=series["bucket"], y=series["energy_mwh"], name="Üretim (MWh)"), secondary_y=False)
        fig.add_trace(go.Scatter(x=series["bucket"], y=series["irradiation_kwh_m2"], name="Işınım (kWh/m²)",
                                 mode="lines+markers"), secondary_y=True)
        fig.update_yaxes(title_text="Enerji (MWh)", secondary_y=False)
        fig.update_yaxes(title_text="Işınım (kWh/m²)", secondary_y=True)
    fig.update_layout(title=f"{bucket_label} üretim ve ışınım")
    show_chart(fig)

    st.markdown("**Çalıştırılan SQL sorgusu**")
    st.code(sql_text, language="sql")

    with st.expander("Salt-okunur SQL sorgusu çalıştır"):
        query = st.text_area("SQL (yalnızca SELECT / WITH)",
                             "SELECT model_name, split_type, rmse, mae, r2\nFROM v_model_leaderboard\n"
                             "WHERE recency_rank = 1\nORDER BY split_type, rmse;", height=130, key="sql_query")
        if st.button("Sorguyu çalıştır", key="sql_run"):
            try:
                st.dataframe(db.run_readonly_query(query, max_rows=500), hide_index=True, use_container_width=True)
            except Exception as exc:  # kullanıcı sorgusundaki her hata arayüzde gösterilir
                st.error(f"Sorgu çalıştırılamadı: {exc}")


# --------------------------------------------------------------------------- #
# Sekme 2: Model Karşılaştırma
# --------------------------------------------------------------------------- #
def render_comparison(plant: pd.Series, capacity_kw: float) -> None:
    split_label = st.radio("Veri bölümü", list(SPLITS), horizontal=True, key="cmp_split")
    table = get_comparison(int(plant["plant_id"]), SPLITS[split_label], capacity_kw)
    if table.empty:
        st.info("Henüz eğitilmiş model yok. Çalıştırın: `python -m src.models.train_all`")
        return
    view = format_comparison(table)
    st.dataframe(view, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in view.columns[2:]})
    st.caption("Skill: 24 saat persistence'a göre beceri skoru (1 − RMSE/RMSE₂₄ₛ). "
               "MAPE/sMAPE yalnızca gündüz saatlerinde (üretim > kurulu gücün %5'i) hesaplanır.")

    cols = st.columns(3)
    for col, metric, title in zip(cols, ("RMSE (MW)", "MAE (MW)", "R²"), ("RMSE", "MAE", "R²")):
        fig = px.bar(view, x="Model", y=metric, color="Tür", text_auto=".3f", title=title)
        fig.update_layout(xaxis_title=None, showlegend=metric == "RMSE (MW)")
        if metric == "R²":
            fig.update_yaxes(range=[max(0.0, view["R²"].min() - 0.02), 1.0])
        with col:
            show_chart(fig)

    st.subheader("Gerçek ve tahmin")
    models = table[table["kind"] == "model"]
    runs = db.get_model_runs(int(plant["plant_id"]), status="completed")
    runs = runs[runs["run_id"].isin(models["run_id"])]
    split = SPLITS[split_label]
    lo, hi = runs[f"{split}_start"].min().date(), runs[f"{split}_end"].max().date()
    left, right = st.columns([1, 2])
    with left:
        window = date_range_input("Tarih aralığı", (lo, min(hi, lo + timedelta(days=6))), lo, hi, f"cmp_range_{split}")
    selected = right.multiselect("Modeller", models["model_name"].tolist(), default=models["model_name"].tolist(),
                                 key="cmp_models")
    if window is None or not selected:
        return
    run_ids = tuple(int(r) for r in models.loc[models["model_name"].isin(selected), "run_id"])
    preds = get_predictions(run_ids, *window)
    if preds.empty:
        st.warning("Seçilen aralıkta tahmin yok.")
        return
    actual = preds.drop_duplicates("ts").set_index("ts")["actual_power_kw"] / MW_TO_KW
    fig = go.Figure(go.Scatter(x=actual.index, y=actual, name="Gerçek", line=dict(width=3, color="#7f7f7f")))
    for name, group in preds.groupby("model_name"):
        fig.add_trace(go.Scatter(x=group["ts"], y=group["predicted_power_kw"] / MW_TO_KW, name=name))
    fig.update_layout(title="Saatlik AC güç: gerçek ve tahmin", yaxis_title="Güç (MW)")
    show_chart(fig)

    daytime = preds[preds["actual_power_kw"] > 0].assign(residual_mw=lambda d: d["residual_kw"] / MW_TO_KW)
    fig = px.histogram(daytime, x="residual_mw", color="model_name", barmode="overlay", nbins=60, opacity=0.6,
                       labels={"residual_mw": "Artık = gerçek − tahmin (MW)", "model_name": "Model"},
                       title="Hata dağılımı (gündüz saatleri)")
    show_chart(fig)


# --------------------------------------------------------------------------- #
# Sekme 3: Canlı Tahmin & Simülasyon
# --------------------------------------------------------------------------- #
def render_live(plant: pd.Series) -> None:
    plant_code, plant_id = plant["plant_code"], int(plant["plant_id"])
    models = inference.available_models(plant_code)
    if not models:
        st.info("Kayıtlı model bulunamadı. Önce `python -m src.models.train_all` çalıştırın.")
        return
    first_ts, last_ts = get_bounds(plant_id)

    c1, c2, c3 = st.columns(3)
    model_name = c1.selectbox("Model", models, key="live_model")
    target_date = c2.date_input("Tarih", value=(last_ts - timedelta(days=1)).date(),
                                min_value=(first_ts + timedelta(days=15)).date(),
                                max_value=(last_ts + timedelta(days=365)).date(), key="live_date", format="DD.MM.YYYY")
    target_hour = c3.slider("Saat (saat sonu etiketi)", 0, 23, 13, key="live_hour",
                            help="Örn. 13 → 12:00–13:00 arasının ortalama üretimi")
    target_ts = pd.Timestamp(datetime.combine(target_date, time(target_hour))).tz_localize(settings.app_timezone)

    try:
        context = get_history(plant_id, target_ts.isoformat())
    except (ValueError, LookupError) as exc:
        st.warning(str(exc))
        return
    if context.is_future:
        st.info(f"Seçilen saat veri aralığının ötesinde. Geçmiş üretim olarak veritabanındaki aynı saate ait en "
                f"güncel {inference.HISTORY_HOURS // 24} günlük kayıt kullanılır; varsayılan hava değerleri "
                f"{(context.reference_ts + timedelta(hours=1)):%d.%m.%Y %H:%M} ölçümünden alınır.")

    key = target_ts.strftime("%Y%m%d%H")
    with st.form("live_form"):
        st.markdown("**Meteorolojik girdiler** — varsayılanlar veritabanındaki ölçümdür; değiştirerek senaryo "
                    "oluşturabilirsiniz.")
        cols = st.columns(4)
        inputs = {}
        for i, (column, label, lo, hi, step) in enumerate(WEATHER_INPUTS):
            default = float(np.clip(context.default_weather[column], lo, hi))
            inputs[column] = cols[i % 4].number_input(label, min_value=lo, max_value=hi, value=default, step=step,
                                                      key=f"{column}_{key}")
        save = st.checkbox("Tahmini `prediction_logs` tablosuna kaydet", value=True, key="live_save")
        submitted = st.form_submit_button("Tahmin et", type="primary")

    if submitted:
        try:
            result = inference.predict_live(plant.to_dict(), get_model(plant_code, model_name), target_ts, inputs,
                                            context)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            st.error(f"Tahmin yapılamadı: {exc}")
            return
        changed = any(abs(inputs[c] - context.default_weather[c]) > 1e-9 for c in inputs)
        mode = "forecast" if context.is_future else ("manual" if changed else "historical")
        if save:
            log_id = db.log_live_prediction(
                plant_id, target_ts, model_name, result.predicted_kw,
                {**inputs, "solar_elevation_deg": result.solar_elevation_deg,
                 "clearness_index": result.clearness_index},
                mode=mode, run_id=get_model(plant_code, model_name).run_id,
            )
            st.success(f"Tahmin kaydedildi (log_id = {log_id}, mod = {mode}).")
        st.session_state["live_result"] = (key, model_name, result)

    stored = st.session_state.get("live_result")
    if stored and stored[0] == key:
        _, shown_model, result = stored
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Tahmin ({shown_model})", f"{result.predicted_kw / MW_TO_KW:,.1f} MW")
        m2.metric("Kapasite faktörü", f"{result.capacity_factor * 100:.1f} %")
        if result.actual_kw is not None:
            m3.metric("Gerçekleşen", f"{result.actual_kw / MW_TO_KW:,.1f} MW",
                      delta=f"{(result.predicted_kw - result.actual_kw) / MW_TO_KW:+,.1f} MW",
                      delta_color="off", help="Delta: tahmin − gerçek")
        else:
            m3.metric("Gerçekleşen", "—")
        m4.metric("Güneş yüksekliği", f"{result.solar_elevation_deg:.1f}°")

        recent = context.frame[inference.TARGET_COLUMN].iloc[-48:] / MW_TO_KW
        fig = go.Figure(go.Scatter(x=recent.index, y=recent, name="Geçmiş üretim", line=dict(color="#7f7f7f")))
        fig.add_trace(go.Scatter(x=[result.target_ts], y=[result.predicted_kw / MW_TO_KW], name="Tahmin",
                                 mode="markers", marker=dict(size=14, symbol="star")))
        if result.actual_kw is not None:
            fig.add_trace(go.Scatter(x=[result.target_ts], y=[result.actual_kw / MW_TO_KW], name="Gerçek",
                                     mode="markers", marker=dict(size=11)))
        fig.update_layout(title="Son 48 saat ve tahmin edilen saat", yaxis_title="Güç (MW)")
        show_chart(fig)

    st.subheader("Son tahmin kayıtları")
    logs = db.get_prediction_logs(plant_id, limit=20)
    if logs.empty:
        st.caption("Henüz kayıt yok.")
    else:
        st.dataframe(
            pd.DataFrame({
                "Kayıt": logs["log_id"],
                "Kayıt zamanı": logs["requested_at"].dt.strftime("%d.%m.%Y %H:%M:%S"),
                "Hedef saat": logs["target_ts"].dt.strftime("%d.%m.%Y %H:%M"),
                "Model": logs["model_name"],
                "Mod": logs["mode"],
                "Tahmin (MW)": logs["predicted_power_kw"] / MW_TO_KW,
                "GHI (W/m²)": logs["input_features"].map(lambda d: d.get("shortwave_radiation")),
                "Bulutluluk (%)": logs["input_features"].map(lambda d: d.get("cloud_cover")),
            }),
            hide_index=True, use_container_width=True,
            column_config={"Tahmin (MW)": st.column_config.NumberColumn(format="%.1f")},
        )


# --------------------------------------------------------------------------- #
# Sekme 4: Açıklanabilirlik (SHAP)
# --------------------------------------------------------------------------- #
def render_shap(plant: pd.Series, capacity_kw: float) -> None:
    code = plant["plant_code"]
    figures = {name: FIGURES_DIR / f"{code}_xgboost_shap_{name}.png" for name in ("summary", "bar", "waterfall")}
    if all(path.exists() for path in figures.values()):
        st.subheader("XGBoost SHAP analizi (Test seti)")
        left, right = st.columns(2)
        left.image(str(figures["summary"]), caption="Her nokta bir saat: renk öznitelik değerini, yatay eksen "
                                                     "tahmine etkisini (MW) gösterir.")
        right.image(str(figures["bar"]), caption="Global önem: ortalama |SHAP| (MW)")
        st.image(str(figures["waterfall"]), caption="Örnek bir saat için tahminin özniteliklere ayrıştırılması")
    else:
        st.info("SHAP grafikleri bulunamadı. Önce `python -m src.models.train_all` çalıştırın.")

    st.subheader("Öznitelik önem skorları (veritabanı: feature_importances)")
    board = get_comparison(int(plant["plant_id"]), "test", capacity_kw)
    run_ids = tuple(int(r) for r in board.loc[board["kind"] == "model", "run_id"]) if not board.empty else ()
    importances = get_importances(run_ids)
    if importances.empty:
        st.caption("Kayıtlı öznitelik önemi yok.")
        return
    c1, c2 = st.columns(2)
    model_name = c1.selectbox("Model", sorted(importances["model_name"].unique()), key="fi_model")
    methods = sorted(importances.loc[importances["model_name"] == model_name, "method"].unique())
    method = c2.selectbox("Yöntem", methods, format_func=lambda m: METHOD_LABELS.get(m, m), key="fi_method")
    subset = importances[(importances["model_name"] == model_name) & (importances["method"] == method)]
    subset = subset.sort_values("importance_rank").head(15)
    fig = px.bar(subset.iloc[::-1], x="importance_score", y="feature_name", orientation="h",
                 error_x="importance_std" if subset["importance_std"].notna().any() else None,
                 labels={"importance_score": METHOD_LABELS.get(method, method), "feature_name": "Öznitelik"},
                 title=f"{model_name} — {METHOD_LABELS.get(method, method)}")
    show_chart(fig)
    st.dataframe(subset[["importance_rank", "feature_name", "importance_score", "importance_std"]].rename(
        columns={"importance_rank": "Sıra", "feature_name": "Öznitelik", "importance_score": "Skor",
                 "importance_std": "Std"}), hide_index=True, use_container_width=True)


# --------------------------------------------------------------------------- #
# Sekme 5: Rapor & Dışa Aktarım
# --------------------------------------------------------------------------- #
LATEX_HEADERS = {
    "RMSE (MW)": "RMSE (MW)", "MAE (MW)": "MAE (MW)", "R²": "$R^2$", "nRMSE (%)": r"nRMSE (\%)",
    "MBE (MW)": "MBE (MW)", "sMAPE (%)": r"sMAPE (\%)", "Gündüz MAPE (%)": r"Gündüz MAPE (\%)",
    "Skill (24s)": "Skill (24s)",
}


def render_export(plant: pd.Series, capacity_kw: float) -> None:
    table = get_comparison(int(plant["plant_id"]), "test", capacity_kw)
    if table.empty:
        st.info("Dışa aktarılacak model sonucu yok.")
        return
    view = format_comparison(table).drop(columns=["Eğitim süresi (sn)"])
    st.subheader("Test seti model karşılaştırması")
    st.dataframe(view, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in view.columns[2:]})

    latex = view.drop(columns=["Tür"]).rename(columns=LATEX_HEADERS).to_latex(
        index=False, escape=False, float_format="%.3f", column_format="l" + "r" * (len(view.columns) - 2),
        caption=f"{plant['name']} test seti model karşılaştırması", label="tab:model_comparison", position="htbp",
    )
    c1, c2 = st.columns(2)
    c1.download_button("📥 CSV olarak indir", view.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{plant['plant_code']}_model_karsilastirma.csv", mime="text/csv",
                       use_container_width=True)
    c2.download_button("📥 LaTeX olarak indir", latex.encode("utf-8"),
                       file_name=f"{plant['plant_code']}_model_karsilastirma.tex", mime="text/x-tex",
                       use_container_width=True)
    st.markdown("**LaTeX önizleme** (`booktabs` paketi gerektirir)")
    st.code(latex, language="latex")


# --------------------------------------------------------------------------- #
# Sayfa
# --------------------------------------------------------------------------- #
def main() -> None:
    status = get_status()
    st.sidebar.title("☀️ GES Üretim Tahmini")
    if not status["ok"]:
        st.error(f"Veritabanına bağlanılamadı ({status['host']}:{status['port']}/{status['database']}): "
                 f"{status['error']}")
        st.code("docker compose up -d\npython -m src.db.database --wait 60 --init --seed-plants\n"
                "python -m src.etl.fetch_and_load\npython -m src.models.train_all", language="bash")
        st.stop()

    plants = get_plants()
    if plants.empty:
        st.warning("Veritabanında üretim verisi olan santral yok. Önce ETL'i çalıştırın: "
                   "`python -m src.etl.fetch_and_load`")
        st.stop()
    codes = plants["plant_code"].tolist()
    default_index = codes.index(settings.default_plant_code) if settings.default_plant_code in codes else 0
    code = st.sidebar.selectbox("Santral", codes, index=default_index, key="plant_select",
                                format_func=lambda c: plants.loc[plants["plant_code"] == c, "name"].iloc[0])
    plant = plants[plants["plant_code"] == code].iloc[0]
    capacity_kw = float(plant["installed_capacity_mw"]) * MW_TO_KW
    st.sidebar.markdown(
        f"**Konum:** {plant['location']}  \n**Koordinat:** {plant['latitude']:.3f}°K, {plant['longitude']:.3f}°D  \n"
        f"**Kurulu güç:** {plant['installed_capacity_mw']:,.0f} MWp  \n**Panel:** {plant['panel_tilt_deg']:.0f}° eğim"
    )
    st.sidebar.caption(f"Veritabanı: {status['host']}:{status['port']}/{status['database']}")

    st.title("Güneş Enerjisi Santrali — Saatlik Üretim Tahmini")
    st.caption(f"{plant['name']} · PostgreSQL / TimescaleDB · SARIMAX, XGBoost, LSTM, GRU")
    tabs = st.tabs(["📊 Genel Bakış & Veritabanı", "🏁 Model Karşılaştırma", "⚡ Canlı Tahmin & Simülasyon",
                    "🔍 Açıklanabilirlik (SHAP)", "📄 Rapor & Dışa Aktarım"])
    with tabs[0]:
        render_overview(plant, status)
    with tabs[1]:
        render_comparison(plant, capacity_kw)
    with tabs[2]:
        render_live(plant)
    with tabs[3]:
        render_shap(plant, capacity_kw)
    with tabs[4]:
        render_export(plant, capacity_kw)


main()
