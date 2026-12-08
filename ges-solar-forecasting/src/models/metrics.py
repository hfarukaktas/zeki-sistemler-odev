"""Değerlendirme metrikleri, fiziksel kısıtlar ve ortak model çıktısı yapısı.

Metrik tanımları (tümü kW ölçeğinde, ``evaluation_metrics`` sütun yorumlarıyla uyumlu):

* RMSE, MAE (kW), R²
* nRMSE (%)          = RMSE / kurulu güç × 100
* MBE (kW)           = ortalama(tahmin − gerçek); pozitif = aşırı tahmin
* sMAPE (%)          = ortalama(2|g − t| / (|g| + |t|)) × 100, yalnızca gündüz saatlerinde
* Daytime-MAPE (%)   = ortalama(|g − t| / g) × 100, yalnızca gündüz saatlerinde
* Skill score        = 1 − RMSE_model / RMSE_referans (referans: 24 saat persistence)

Gündüz saati: gerçek üretim > kurulu gücün ``DAYTIME_THRESHOLD_RATIO`` katı (%5).
Küçük paydaların MAPE'yi şişirmesini önlemek için şafak/alacakaranlık saatleri
bu eşikle dışarıda bırakılır.

Not: Gece saatlerinde hem gerçek değer hem (fiziksel kırpma sonrası) tahmin 0
olduğundan, tüm saatler üzerinden hesaplanan RMSE ve R² iyimser görünür. Bu
nedenle ``daytime_rmse`` da hesaplanır ve raporlanır.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.config import DAYTIME_THRESHOLD_RATIO


# --------------------------------------------------------------------------- #
# Fiziksel kısıtlar
# --------------------------------------------------------------------------- #
def apply_physical_constraints(
    y_pred_kw: np.ndarray | pd.Series,
    ghi: np.ndarray | pd.Series,
    capacity_kw: float | None = None,
) -> np.ndarray:
    """Tahminlere fiziksel kısıt uygular.

    1. Negatif tahminler 0'a kırpılır: ``np.clip(y_pred, 0, None)``.
    2. Işınım yoksa (GHI = 0, gece) üretim 0'dır.
    3. (Opsiyonel) Üretim kurulu gücü aşamaz.
    """
    pred = np.clip(np.asarray(y_pred_kw, dtype=float), 0.0, None)
    ghi_arr = np.asarray(ghi, dtype=float)
    if ghi_arr.shape != pred.shape:
        raise ValueError(f"Tahmin ({pred.shape}) ve GHI ({ghi_arr.shape}) boyutları uyuşmuyor.")
    pred[ghi_arr <= 0.0] = 0.0
    if capacity_kw is not None:
        pred = np.minimum(pred, capacity_kw)
    return pred


# --------------------------------------------------------------------------- #
# Metrikler
# --------------------------------------------------------------------------- #
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mbe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def nrmse(y_true: np.ndarray, y_pred: np.ndarray, capacity_kw: float) -> float:
    return rmse(y_true, y_pred) / capacity_kw * 100.0


def daytime_mask(y_true: np.ndarray, capacity_kw: float, threshold_ratio: float = DAYTIME_THRESHOLD_RATIO) -> np.ndarray:
    return np.asarray(y_true, dtype=float) > threshold_ratio * capacity_kw


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(t) + np.abs(p)
    valid = denom > 0
    if not valid.any():
        return float("nan")
    return float(np.mean(2.0 * np.abs(t[valid] - p[valid]) / denom[valid]) * 100.0)


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    t, p = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    valid = t != 0
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(t[valid] - p[valid]) / np.abs(t[valid])) * 100.0)


def skill_score(y_true: np.ndarray, y_pred: np.ndarray, y_reference: np.ndarray) -> float:
    """Referans modele (persistence) göre beceri: 1 − RMSE_model / RMSE_ref."""
    reference_rmse = rmse(y_true, y_reference)
    return float(1.0 - rmse(y_true, y_pred) / reference_rmse) if reference_rmse > 0 else float("nan")


def evaluate_forecast(
    y_true_kw: np.ndarray | pd.Series,
    y_pred_kw: np.ndarray | pd.Series,
    capacity_kw: float,
    y_reference_kw: np.ndarray | pd.Series | None = None,
    daytime_threshold_ratio: float = DAYTIME_THRESHOLD_RATIO,
) -> dict[str, float]:
    """Tüm metrikleri tek sözlükte döndürür (anahtarlar ``evaluation_metrics`` sütunlarıyla aynı)."""
    t = np.asarray(y_true_kw, dtype=float)
    p = np.asarray(y_pred_kw, dtype=float)
    if t.shape != p.shape:
        raise ValueError(f"Gerçek ({t.shape}) ve tahmin ({p.shape}) boyutları uyuşmuyor.")
    if not (np.isfinite(t).all() and np.isfinite(p).all()):
        raise ValueError("Gerçek değerlerde veya tahminlerde NaN/sonsuz değer var.")
    day = daytime_mask(t, capacity_kw, daytime_threshold_ratio)
    result = {
        "rmse": rmse(t, p),
        "mae": mae(t, p),
        "r2": float(r2_score(t, p)),
        "nrmse": nrmse(t, p, capacity_kw),
        "mbe": mbe(t, p),
        "smape": smape(t[day], p[day]) if day.any() else float("nan"),
        "daytime_mape": mape(t[day], p[day]) if day.any() else float("nan"),
        "daytime_rmse": rmse(t[day], p[day]) if day.any() else float("nan"),
        "skill_score": float("nan"),
        "n_samples": int(len(t)),
        "n_daytime_samples": int(day.sum()),
    }
    if y_reference_kw is not None:
        ref = np.asarray(y_reference_kw, dtype=float)
        if ref.shape != t.shape:
            raise ValueError("Referans tahmin boyutu gerçek değerlerle uyuşmuyor.")
        result["skill_score"] = skill_score(t, p, ref)
    return result


# --------------------------------------------------------------------------- #
# Ortak model çıktısı sözleşmesi
# --------------------------------------------------------------------------- #
@dataclass
class ModelResult:
    """Her eğitim fonksiyonunun ``train_all`` orkestratörüne döndürdüğü yapı.

    ``predictions_kw``: bölüm adı -> fiziksel kısıt uygulanmış tahmin serisi (index = ts, kW).
    ``importances``: yöntem (shap/gain/permutation/gradient) -> feature_name,
    importance_score[, importance_std] sütunlu DataFrame.
    """

    model_name: str
    model_family: str
    hyperparameters: dict[str, Any]
    feature_names: list[str]
    predictions_kw: dict[str, pd.Series]
    training_duration_sec: float
    artifact_path: Path
    importances: dict[str, pd.DataFrame] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
