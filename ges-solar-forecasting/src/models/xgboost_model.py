"""XGBoost: TimeSeriesSplit + RandomizedSearchCV hiperparametre optimizasyonu ve SHAP analizi.

Eğitim protokolü
----------------
1. Hiperparametre araması yalnızca Train üzerinde, ``TimeSeriesSplit`` (genişleyen
   pencere) çapraz doğrulamasıyla yapılır; erken durdurma kullanılmaz.
2. En iyi parametrelerle, Validation seti üzerinde erken durdurma ile en uygun ağaç
   sayısı belirlenir (Validation'ın görevi zaten ayar yapmaktır; Test'e dokunulmaz).
3. Nihai model bu ağaç sayısıyla Train'de yeniden eğitilir. Böylece booster'da
   fazladan ağaç kalmaz ve SHAP tam olarak ``predict`` edilen modeli açıklar.

Ağaç modelleri ölçek-bağımsız olduğundan öznitelikler ham birimleriyle kullanılır;
bu SHAP grafiklerini (W/m², °C, kW) doğrudan yorumlanabilir kılar.

SHAP birimleri: Model kapasite faktörünü tahmin eder; SHAP değerleri kurulu güçle
(MW) çarpılarak MW cinsine çevrilir. ``feature_importances`` tablosunda
``shap`` = ortalama |SHAP| (MW), ``gain`` = normalize toplam kazanç (toplamı 1).
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from src.config import settings  # noqa: E402
from src.features.engineering import ForecastDataset  # noqa: E402
from src.models.metrics import ModelResult, apply_physical_constraints  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_NAME = "XGBoost"
MODEL_FAMILY = "tree_ensemble"

PARAM_DISTRIBUTIONS: dict[str, Any] = {
    "n_estimators": randint(200, 900),
    "max_depth": randint(3, 10),
    "learning_rate": loguniform(0.01, 0.2),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.5, 0.5),
    "min_child_weight": randint(1, 20),
    "reg_lambda": loguniform(1e-2, 10.0),
    "reg_alpha": loguniform(1e-4, 1.0),
}

# Türkçe grafik etiketleri için okunur öznitelik adları
FEATURE_LABELS: dict[str, str] = {
    "shortwave_radiation": "GHI (W/m²)",
    "direct_normal_irradiance": "DNI (W/m²)",
    "diffuse_radiation": "DHI (W/m²)",
    "temperature_2m": "Sıcaklık (°C)",
    "relative_humidity": "Bağıl nem (%)",
    "cloud_cover": "Bulutluluk (%)",
    "wind_speed": "Rüzgâr hızı (m/s)",
    "cos_zenith": "cos(zenit)",
    "extraterrestrial_horizontal": "Atmosfer dışı ışınım (W/m²)",
    "clearness_index": "Berraklık indeksi",
    "hour_sin": "Saat (sin)",
    "hour_cos": "Saat (cos)",
    "doy_sin": "Yılın günü (sin)",
    "doy_cos": "Yılın günü (cos)",
    "month_sin": "Ay (sin)",
    "month_cos": "Ay (cos)",
    "power_lag_1h": "Üretim t-1 (MW)",
    "power_lag_2h": "Üretim t-2 (MW)",
    "power_lag_24h": "Üretim t-24 (MW)",
    "power_lag_48h": "Üretim t-48 (MW)",
    "radiation_lag_1h": "GHI t-1 (W/m²)",
    "poa_lag_1h": "POA t-1 (W/m²)",
    "module_temp_lag_1h": "Panel sıcaklığı t-1 (°C)",
    "rolling_mean_3h": "Üretim ort. 3s (MW)",
    "rolling_std_6h": "Üretim std 6s (MW)",
    "rolling_max_24h": "Üretim maks. 24s (MW)",
}
# Grafiklerde okunurluk için kW -> MW gösterilen güç öznitelikleri (yalnızca görüntü)
POWER_FEATURES_KW = frozenset(
    {"power_lag_1h", "power_lag_2h", "power_lag_24h", "power_lag_48h",
     "rolling_mean_3h", "rolling_std_6h", "rolling_max_24h"}
)


def _common_params(random_state: int, n_jobs: int) -> dict[str, Any]:
    return {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "random_state": random_state,
        "n_jobs": n_jobs,
        "verbosity": 0,
    }


def compute_shap(model: XGBRegressor, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """TreeExplainer ile SHAP değerleri (model çıktı birimi: kapasite faktörü)."""
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(X), dtype=float)
    base_value = float(np.ravel(explainer.expected_value)[0])
    return values, base_value


def make_explanation(values_cf: np.ndarray, base_cf: float, X: pd.DataFrame, capacity_mw: float) -> shap.Explanation:
    """SHAP değerlerini MW'a çeviren, güç özniteliklerini MW gösteren ve Türkçe etiketli Explanation."""
    data = X.to_numpy(dtype=float).copy()
    for j, column in enumerate(X.columns):
        if column in POWER_FEATURES_KW:
            data[:, j] /= 1000.0
    return shap.Explanation(
        values=values_cf * capacity_mw,
        base_values=np.full(len(X), base_cf * capacity_mw),
        data=data,
        feature_names=[FEATURE_LABELS.get(c, c) for c in X.columns],
    )


def _translate_other_features(axis: Any) -> None:
    """shap'in "Sum of N other features" / "N other features" etiketlerini Türkçeleştirir."""
    labels = [t.get_text() for t in axis.get_yticklabels()]
    translated = [re.sub(r"^(?:Sum of )?(\d+) other features$", r"Diğer \1 öznitelik (toplam)", t) for t in labels]
    if translated != labels:
        axis.set_yticks(axis.get_yticks(), translated)


def _translate_axes(xlabel: str) -> None:
    """shap'in İngilizce eksen/renk çubuğu etiketlerini Türkçeleştirir."""
    figure = plt.gcf()
    figure.axes[0].set_xlabel(xlabel)
    _translate_other_features(figure.axes[0])
    for axis in figure.axes[1:]:
        if axis.get_ylabel() == "Feature value":
            axis.set_ylabel("Öznitelik değeri")
            labels = [t.get_text() for t in axis.get_yticklabels()]
            axis.set_yticklabels(["Düşük" if t == "Low" else "Yüksek" if t == "High" else t for t in labels])


def save_shap_figures(explanation: shap.Explanation, sample_index: int, sample_label: str,
                      figures_dir: Path, prefix: str) -> dict[str, Path]:
    """Özet (beeswarm), ortalama |SHAP| çubuk ve örnek saat waterfall grafiklerini kaydeder."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    shap.plots.beeswarm(explanation, max_display=15, show=False)
    _translate_axes("SHAP değeri: tahmine etkisi (MW)")
    plt.gcf().axes[0].set_title("SHAP Özet Grafiği — XGBoost", fontsize=11)
    paths["summary"] = figures_dir / f"{prefix}_shap_summary.png"
    plt.savefig(paths["summary"], dpi=150, bbox_inches="tight")
    plt.close("all")

    shap.plots.bar(explanation, max_display=15, show=False)
    _translate_axes("ortalama |SHAP değeri| (MW)")
    plt.gcf().axes[0].set_title("Global Öznitelik Önemi — XGBoost", fontsize=11)
    paths["bar"] = figures_dir / f"{prefix}_shap_bar.png"
    plt.savefig(paths["bar"], dpi=150, bbox_inches="tight")
    plt.close("all")

    shap.plots.waterfall(explanation[sample_index], max_display=12, show=False)
    _translate_other_features(plt.gcf().axes[0])
    plt.title(f"Örnek saat SHAP açıklaması — {sample_label} (MW)", fontsize=11)
    paths["waterfall"] = figures_dir / f"{prefix}_shap_waterfall.png"
    plt.savefig(paths["waterfall"], dpi=150, bbox_inches="tight")
    plt.close("all")
    return paths


def _select_example_hour(test: pd.DataFrame, predictions_kw: np.ndarray, capacity_kw: float) -> int:
    """Waterfall için temsili bir gündüz saati: yüksek üretim + parçalı bulutluluk."""
    daytime = np.flatnonzero(predictions_kw > 0.2 * capacity_kw)
    if daytime.size == 0:
        return int(np.argmax(predictions_kw))
    cloud = test["cloud_cover"].to_numpy()[daytime]
    return int(daytime[np.argmin(np.abs(cloud - 50.0))])


def train_xgboost(
    dataset: ForecastDataset,
    output_dir: Path,
    shap_dir: Path,
    figures_dir: Path,
    n_iter: int = 30,
    cv_splits: int = 4,
    early_stopping_rounds: int = 50,
    random_state: int = settings.random_seed,
) -> ModelResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    shap_dir.mkdir(parents=True, exist_ok=True)
    features = list(dataset.feature_names)
    X_train, y_train = dataset.X("train"), dataset.y("train")
    X_val, y_val = dataset.X("val"), dataset.y("val")
    n_cores = os.cpu_count() or 4
    started = time.perf_counter()

    # 1) Train içinde zaman serisi çapraz doğrulamalı rastgele arama
    search = RandomizedSearchCV(
        estimator=XGBRegressor(**_common_params(random_state, n_jobs=1)),
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=cv_splits),
        n_jobs=n_cores,
        random_state=random_state,
        refit=False,
    )
    # XGBoost eğitimi GIL'i serbest bıraktığı için thread havuzu yeterli; süreç havuzu
    # (loky) Python 3.13'te çıkışta gereksiz ResourceTracker uyarıları üretiyor.
    with joblib.parallel_config(backend="threading"):
        search.fit(X_train, y_train)
    best_params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    cv_rmse_cf = float(-search.best_score_)
    logger.info("XGBoost CV en iyi RMSE (kapasite faktörü) = %.5f, parametreler: %s", cv_rmse_cf, best_params)

    # 2) Validation ile erken durdurma -> en uygun ağaç sayısı
    tuned = {k: v for k, v in best_params.items() if k != "n_estimators"}
    probe = XGBRegressor(
        **_common_params(random_state, n_jobs=n_cores),
        **tuned,
        n_estimators=5000,
        early_stopping_rounds=early_stopping_rounds,
        eval_metric="rmse",
    )
    probe.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    best_n_estimators = int(probe.best_iteration) + 1

    # 3) Nihai model: tam olarak en iyi ağaç sayısıyla yeniden eğitim
    model = XGBRegressor(**_common_params(random_state, n_jobs=n_cores), **tuned, n_estimators=best_n_estimators)
    model.fit(X_train, y_train)
    duration = time.perf_counter() - started

    predictions: dict[str, pd.Series] = {}
    raw_test_cf = None
    for name in ("train", "val", "test"):
        X = dataset.X(name)
        y_hat = model.predict(X)
        if name == "test":
            raw_test_cf = y_hat
        ghi = X["shortwave_radiation"].to_numpy()
        kw = apply_physical_constraints(dataset.to_kw(y_hat), ghi, dataset.capacity_kw)
        predictions[name] = pd.Series(kw, index=dataset.timestamps(name), name="predicted_power_kw")

    model_path = output_dir / "xgboost.json"
    model.save_model(model_path)

    # --- Öznitelik önemleri: gain ---
    gain = model.get_booster().get_score(importance_type="total_gain")
    gain_series = pd.Series({f: float(gain.get(f, 0.0)) for f in features})
    gain_series = gain_series / gain_series.sum() if gain_series.sum() > 0 else gain_series

    # --- SHAP (Test seti) ---
    X_test = dataset.X("test")
    shap_values, base_value = compute_shap(model, X_test)
    additivity_error = float(np.max(np.abs(base_value + shap_values.sum(axis=1) - raw_test_cf)))
    if additivity_error > 1e-3:
        raise RuntimeError(f"SHAP toplanabilirlik hatası çok büyük: {additivity_error:.2e}")
    capacity_mw = dataset.capacity_kw / 1000.0
    mean_abs_shap_mw = np.abs(shap_values).mean(axis=0) * capacity_mw

    test_ts = dataset.timestamps("test")
    shap_path = shap_dir / f"{dataset.plant['plant_code']}_xgboost_shap.npz"
    np.savez_compressed(
        shap_path,
        shap_values=shap_values,
        base_value=np.array([base_value]),
        X=X_test.to_numpy(dtype=float),
        feature_names=np.array(features),
        # Sabit genişlikli unicode: dosya allow_pickle=False ile güvenle yüklenebilsin.
        timestamps_utc=np.array(test_ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), dtype="U20"),
        y_pred_cf=raw_test_cf,
        y_true_cf=dataset.y("test"),
        capacity_mw=np.array([capacity_mw]),
    )

    example = _select_example_hour(X_test, predictions["test"].to_numpy(), dataset.capacity_kw)
    example_label = test_ts[example].strftime("%d.%m.%Y %H:%M")
    explanation = make_explanation(shap_values, base_value, X_test, capacity_mw)
    figure_paths = save_shap_figures(explanation, example, example_label, figures_dir,
                                     prefix=f"{dataset.plant['plant_code']}_xgboost")

    hyperparameters = {
        **tuned,
        "n_estimators": best_n_estimators,
        "cv_n_estimators": int(best_params.get("n_estimators", 0)),
        "cv_rmse_capacity_factor": cv_rmse_cf,
        "search": {"method": "RandomizedSearchCV", "n_iter": n_iter, "cv": f"TimeSeriesSplit(n_splits={cv_splits})",
                   "scoring": "neg_root_mean_squared_error"},
        "early_stopping_rounds": early_stopping_rounds,
        "target": "capacity_factor",
        "shap_additivity_max_error": additivity_error,
    }
    importances = {
        "shap": pd.DataFrame({"feature_name": features, "importance_score": mean_abs_shap_mw}),
        "gain": pd.DataFrame({"feature_name": gain_series.index, "importance_score": gain_series.to_numpy()}),
    }
    logger.info("XGBoost tamamlandı: %d ağaç, süre=%.1f sn", best_n_estimators, duration)
    return ModelResult(
        model_name=MODEL_NAME,
        model_family=MODEL_FAMILY,
        hyperparameters=hyperparameters,
        feature_names=features,
        predictions_kw=predictions,
        training_duration_sec=duration,
        artifact_path=model_path,
        importances=importances,
        extras={
            "shap_path": shap_path,
            "figures": figure_paths,
            "shap_example_ts": test_ts[example].isoformat(),
            "cv_results": pd.DataFrame(search.cv_results_)[
                ["params", "mean_test_score", "std_test_score", "rank_test_score"]
            ].sort_values("rank_test_score"),
        },
    )
