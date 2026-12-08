"""SARIMAX: eksojen meteoroloji değişkenli istatistiksel baz model (statsmodels).

Model: kapasite faktörü y_t için
    y_t = c + β·x_t + u_t,   u_t ~ ARMA(p, q) × mevsimsel AR(P)_24
Burada x_t hedef saatin (Train'de fit edilmiş StandardScaler ile ölçeklenmiş)
meteoroloji ve güneş geometrisi değişkenleridir.

Kalıcılık: statsmodels sonuç nesnesi tüm Kalman filtresi matrislerini sakladığı için
(~1 GB) yalnızca parametreler, model tanımı ve ölçekleyici ``sarimax.joblib`` olarak
kaydedilir. Model ``build_filtered_results`` ile herhangi bir geçmiş üzerinde sabit
parametrelerle yeniden kurulur (canlı tahmin: geçmişi filtrele, ``forecast(1, exog)``).

Adil karşılaştırma: Parametreler yalnızca Train'de kestirilir. Val/Test tahminleri,
sabit parametrelerle Kalman filtresinin gözlemleri saat saat işlemesiyle elde edilen
**1 adım ileri** tahminlerdir (``results.extend``). Böylece SARIMAX da diğer
modeller gibi t anını tahmin ederken t-1'e kadar ölçülmüş üretimi kullanır;
çok adımlı ``forecast(steps=n)`` kullanılmaz.
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import settings
from src.features.engineering import ForecastDataset
from src.models.metrics import ModelResult, apply_physical_constraints, rmse

logger = logging.getLogger(__name__)

MODEL_NAME = "SARIMAX"
MODEL_FAMILY = "statistical"


def build_filtered_results(checkpoint: dict[str, Any], y: np.ndarray, exog_raw: pd.DataFrame | np.ndarray):
    """Kaydedilmiş parametrelerle verilen geçmiş üzerinde Kalman filtresini çalıştırır.

    ``y``: kapasite faktörü serisi; ``exog_raw``: ölçeklenmemiş eksojen değişkenler
    (``checkpoint["exog_columns"]`` sırasıyla). Dönen sonuç nesnesiyle ``extend`` (1 adım
    ileri filtreleme) veya ``forecast(1, exog=...)`` yapılabilir.
    """
    raw = exog_raw[checkpoint["exog_columns"]].to_numpy(dtype=float) if isinstance(exog_raw, pd.DataFrame) else exog_raw
    model = SARIMAX(
        np.asarray(y, dtype=float),
        exog=checkpoint["scaler"].transform(raw),
        order=tuple(checkpoint["order"]),
        seasonal_order=tuple(checkpoint["seasonal_order"]),
        trend=checkpoint["trend"],
        enforce_stationarity=checkpoint["enforce_stationarity"],
        enforce_invertibility=checkpoint["enforce_invertibility"],
    )
    return model.filter(np.asarray(checkpoint["params"], dtype=float))


def load_sarimax(path: Path | str) -> dict[str, Any]:
    return joblib.load(path)


def sarimax_permutation_importance(
    results: Any,
    dataset: ForecastDataset,
    y_future: np.ndarray,
    x_future: np.ndarray,
    n_val: int,
    exog_columns: list[str],
    repeats: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Test döneminde her eksojen değişkeni karıştırıp sabit parametreli 1 adım ileri
    filtrelemedeki RMSE artışını (MW) ölçer; LSTM/GRU ile aynı yöntem ve birim."""
    test_ts = dataset.timestamps("test")
    ghi = dataset.frame.loc[test_ts, "shortwave_radiation"].to_numpy()
    actual = dataset.frame.loc[test_ts, "ac_power_kw"].to_numpy()

    def score(exog_values: np.ndarray) -> float:
        fitted = np.asarray(results.extend(y_future, exog=exog_values).fittedvalues)[n_val:]
        return rmse(actual, apply_physical_constraints(dataset.to_kw(fitted), ghi, dataset.capacity_kw))

    baseline = score(x_future)
    rows = []
    for j, name in enumerate(exog_columns):
        increases = []
        for _ in range(repeats):
            permuted = x_future.copy()
            permuted[n_val:, j] = x_future[n_val:, j][rng.permutation(len(x_future) - n_val)]
            increases.append((score(permuted) - baseline) / 1000.0)
        rows.append({"feature_name": name, "importance_score": float(np.mean(increases)),
                     "importance_std": float(np.std(increases))})
    return pd.DataFrame(rows)


def train_sarimax(
    dataset: ForecastDataset,
    output_dir: Path,
    order: tuple[int, int, int] = (2, 0, 1),
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 24),
    trend: str = "c",
    max_train_hours: int | None = None,
    maxiter: int = 200,
    permutation_repeats: int = 3,
    random_state: int = settings.random_seed,
) -> ModelResult:
    """SARIMAX'ı Train'de fit eder, Train/Val/Test için 1 adım ileri tahmin üretir.

    ``max_train_hours`` verilirse parametreler Train döneminin yalnızca son N saatinde
    kestirilir (hesaplama süresini sınırlamak için); Val/Test tahminleri yine tam yapılır.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    exog_columns = list(dataset.sarimax_exog)
    scaler = dataset.fit_scaler(exog_columns)

    def exog(name: str) -> np.ndarray:
        return scaler.transform(dataset.X(name, exog_columns).to_numpy(dtype=float))

    y_train, x_train = dataset.y("train"), exog("train")
    train_ts = dataset.timestamps("train")
    if max_train_hours is not None and len(y_train) > max_train_hours:
        y_train, x_train, train_ts = y_train[-max_train_hours:], x_train[-max_train_hours:], train_ts[-max_train_hours:]
        logger.info("SARIMAX parametreleri Train'in son %d saatinde kestiriliyor.", max_train_hours)

    started = time.perf_counter()
    model = SARIMAX(
        y_train,
        exog=x_train,
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        results = model.fit(disp=False, maxiter=maxiter, method="lbfgs")
    converged = bool(results.mle_retvals.get("converged", True)) if results.mle_retvals else True
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        converged = False

    # Val + Test: Train sonundaki durumdan devam eden, sabit parametreli 1 adım ileri filtreleme.
    y_future = np.concatenate([dataset.y("val"), dataset.y("test")])
    x_future = np.vstack([exog("val"), exog("test")])
    extended = results.extend(y_future, exog=x_future)
    duration = time.perf_counter() - started

    n_val = len(dataset.y("val"))
    raw_predictions = {
        "train": (train_ts, np.asarray(results.fittedvalues)),
        "val": (dataset.timestamps("val"), np.asarray(extended.fittedvalues)[:n_val]),
        "test": (dataset.timestamps("test"), np.asarray(extended.fittedvalues)[n_val:]),
    }
    predictions: dict[str, pd.Series] = {}
    for name, (ts, y_hat) in raw_predictions.items():
        ghi = dataset.frame.loc[ts, "shortwave_radiation"].to_numpy()
        kw = apply_physical_constraints(dataset.to_kw(y_hat), ghi, dataset.capacity_kw)
        predictions[name] = pd.Series(kw, index=ts, name="predicted_power_kw")

    importance = sarimax_permutation_importance(
        results, dataset, y_future, x_future, n_val, exog_columns, permutation_repeats,
        np.random.default_rng(random_state),
    )

    param_names = list(results.model.param_names)
    model_path = output_dir / "sarimax.joblib"
    joblib.dump(
        {
            "params": np.asarray(results.params, dtype=float),
            "param_names": param_names,
            "order": list(order),
            "seasonal_order": list(seasonal_order),
            "trend": trend,
            "enforce_stationarity": False,
            "enforce_invertibility": False,
            "exog_columns": exog_columns,
            "scaler": scaler,
            "target": "capacity_factor",
            "capacity_kw": dataset.capacity_kw,
            "fit_start": train_ts[0].isoformat(),
            "fit_end": train_ts[-1].isoformat(),
        },
        model_path,
    )
    hyperparameters = {
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "trend": trend,
        "exog": exog_columns,
        "target": "capacity_factor",
        "fit_hours": int(len(y_train)),
        "fit_start": train_ts[0].isoformat(),
        "aic": float(results.aic),
        "bic": float(results.bic),
        "log_likelihood": float(results.llf),
        "converged": converged,
        "coefficients": {name: float(value) for name, value in zip(param_names, np.asarray(results.params))},
    }
    logger.info("SARIMAX tamamlandı: AIC=%.1f, yakınsama=%s, süre=%.1f sn", results.aic, converged, duration)
    return ModelResult(
        model_name=MODEL_NAME,
        model_family=MODEL_FAMILY,
        hyperparameters=hyperparameters,
        feature_names=exog_columns,
        predictions_kw=predictions,
        training_duration_sec=duration,
        artifact_path=model_path,
        importances={"permutation": importance},
    )
