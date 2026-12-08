"""PyTorch LSTM ve GRU: çok değişkenli pencere tabanlı 1 saat ileri tahmin.

Girdi penceresi: hedef saat t için t-23 … t aralığındaki 24 adım. Her adımın öznitelik
vektörü o saatin meteorolojisi, güneş geometrisi, takvim kodlaması ile
``power_lag_1h`` (bir önceki saatin üretimi) ve ``power_lag_24h``'den oluşur. Böylece
son adımda t saatinin hava verisi ve yalnızca t-1'e kadarki üretim bulunur; bilgi
seti XGBoost ve SARIMAX ile aynıdır.

Pencereler sürekli seri üzerinde kurulur ve hedef saatin bölümüne atanır: Val/Test
pencereleri önceki bölümün son saatlerini geçmiş olarak kullanabilir (tahmin anında
bilinen veri; sızıntı değildir). Ölçekleyici yalnızca Train satırlarında fit edilir.

Eğitim: AdamW, MSE kaybı, ReduceLROnPlateau öğrenme oranı zamanlayıcısı, en iyi
ağırlıkları geri yükleyen EarlyStopping, gradyan kırpma. Tekrarlanabilirlik için
CPU ve sabit tohum kullanılır.

Açıklanabilirlik: Test setinde permütasyon önemi (bir özniteliğin tüm zaman
adımlarındaki değerleri örnekler arasında karıştırılır; RMSE artışı MW cinsinden).
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEQUENCE_WINDOW_HOURS, settings
from src.features.engineering import ForecastDataset
from src.models.metrics import ModelResult, apply_physical_constraints, rmse

logger = logging.getLogger(__name__)

MODEL_FAMILY = "deep_learning"
CELL_NAMES = {"lstm": "LSTM", "gru": "GRU"}


@dataclass(frozen=True)
class RecurrentConfig:
    cell: str = "lstm"
    window: int = SEQUENCE_WINDOW_HOURS
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    batch_size: int = 256
    max_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 8
    scheduler_patience: int = 3
    scheduler_factor: float = 0.5
    grad_clip_norm: float = 1.0
    permutation_repeats: int = 3
    random_state: int = settings.random_seed


class RecurrentForecaster(nn.Module):
    """LSTM veya GRU gövdesi + son gizli durumdan tek çıktı üreten MLP başlığı."""

    def __init__(self, cell: str, n_features: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        if cell not in CELL_NAMES:
            raise ValueError(f"Geçersiz hücre tipi: {cell}")
        rnn_class = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_class(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :]).squeeze(-1)


class EarlyStopping:
    """Doğrulama kaybı ``patience`` epoch boyunca iyileşmezse durdurur; en iyi ağırlıkları saklar."""

    def __init__(self, patience: int, min_delta: float = 1e-7) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_state: dict[str, torch.Tensor] | None = None
        self.counter = 0

    def step(self, loss: float, model: nn.Module, epoch: int) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss, self.best_epoch, self.counter = loss, epoch, 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_window_positions(index: pd.DatetimeIndex, window: int) -> np.ndarray:
    """Tam ``window`` saatlik kesintisiz geçmişi olan hedef satırlarının konumları."""
    positions = np.arange(window - 1, len(index))
    span = (index[positions] - index[positions - (window - 1)]) / pd.Timedelta(hours=1)
    return positions[np.asarray(span) == window - 1]


def make_windows(features: np.ndarray, positions: np.ndarray, window: int) -> np.ndarray:
    """(n_satır, n_öznitelik) -> (n_pencere, window, n_öznitelik); pencere sonu = hedef satır."""
    view = np.lib.stride_tricks.sliding_window_view(features, window, axis=0)  # (n-w+1, f, w)
    return np.ascontiguousarray(view[positions - (window - 1)].transpose(0, 2, 1))


def _predict(model: nn.Module, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            outputs.append(model(torch.from_numpy(X[start:start + batch_size])).numpy())
    return np.concatenate(outputs) if outputs else np.empty(0)


def permutation_importance(
    model: nn.Module,
    X: np.ndarray,
    y_kw: np.ndarray,
    ghi: np.ndarray,
    capacity_kw: float,
    feature_names: list[str],
    repeats: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Her özniteliği tüm zaman adımlarında örnekler arası karıştırır; RMSE artışı (MW)."""
    def score(inputs: np.ndarray) -> float:
        kw = apply_physical_constraints(_predict(model, inputs) * capacity_kw, ghi, capacity_kw)
        return rmse(y_kw, kw)

    baseline = score(X)
    rows = []
    for j, name in enumerate(feature_names):
        increases = []
        for _ in range(repeats):
            permuted = X.copy()
            permuted[:, :, j] = X[rng.permutation(len(X)), :, j]
            increases.append((score(permuted) - baseline) / 1000.0)
        rows.append({"feature_name": name, "importance_score": float(np.mean(increases)),
                     "importance_std": float(np.std(increases))})
    return pd.DataFrame(rows)


def train_recurrent(dataset: ForecastDataset, output_dir: Path, config: RecurrentConfig | None = None) -> ModelResult:
    config = config or RecurrentConfig()
    model_name = CELL_NAMES[config.cell]
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(config.random_state)
    device = torch.device("cpu")

    feature_names = list(dataset.sequence_feature_names)
    scaler = dataset.fit_scaler(feature_names)
    features = scaler.transform(dataset.frame[feature_names].to_numpy(dtype=float)).astype(np.float32)
    target = (dataset.frame["ac_power_kw"].to_numpy(dtype=float) / dataset.capacity_kw).astype(np.float32)
    index = pd.DatetimeIndex(dataset.frame.index)

    positions = build_window_positions(index, config.window)
    X_all = make_windows(features, positions, config.window)
    y_all = target[positions]
    split_of = dataset.frame["split"].to_numpy()[positions]
    part = {name: np.flatnonzero(split_of == name) for name in ("train", "val", "test")}

    generator = torch.Generator().manual_seed(config.random_state)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_all[part["train"]]), torch.from_numpy(y_all[part["train"]])),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    X_val, y_val = X_all[part["val"]], y_all[part["val"]]

    model = RecurrentForecaster(config.cell, len(feature_names), config.hidden_size, config.num_layers, config.dropout)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.scheduler_factor, patience=config.scheduler_patience
    )
    loss_fn = nn.MSELoss()
    stopper = EarlyStopping(config.early_stopping_patience)
    history: list[dict[str, float]] = []

    started = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            running += loss.item() * len(xb)
            seen += len(xb)
        val_loss = float(np.mean((_predict(model, X_val) - y_val) ** 2))
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        logger.info("%s epoch %d: train_mse=%.6f val_mse=%.6f lr=%.1e", model_name, epoch,
                    running / seen, val_loss, optimizer.param_groups[0]["lr"])
        if stopper.step(val_loss, model, epoch):
            logger.info("%s erken durduruldu (en iyi epoch %d).", model_name, stopper.best_epoch)
            break
    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    duration = time.perf_counter() - started

    predictions: dict[str, pd.Series] = {}
    test_inputs = None
    for name, idx in part.items():
        ts = index[positions[idx]]
        ghi = dataset.frame.loc[ts, "shortwave_radiation"].to_numpy()
        kw = apply_physical_constraints(_predict(model, X_all[idx]) * dataset.capacity_kw, ghi, dataset.capacity_kw)
        predictions[name] = pd.Series(kw, index=ts, name="predicted_power_kw")
        if name == "test":
            test_inputs = (X_all[idx], dataset.frame.loc[ts, "ac_power_kw"].to_numpy(), ghi)

    importance = permutation_importance(
        model, *test_inputs, dataset.capacity_kw, feature_names, config.permutation_repeats,
        np.random.default_rng(config.random_state),
    )

    model_path = output_dir / f"{config.cell}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": asdict(config),
            "n_features": len(feature_names),
            "feature_names": feature_names,
            "target": "capacity_factor",
            "capacity_kw": dataset.capacity_kw,
        },
        model_path,
    )
    scaler_path = output_dir / f"{config.cell}_scaler.joblib"
    joblib.dump({"scaler": scaler, "feature_names": feature_names, "window": config.window}, scaler_path)

    hyperparameters: dict[str, Any] = {
        **asdict(config),
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history),
        "best_val_mse": stopper.best_loss,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau",
        "target": "capacity_factor",
    }
    logger.info("%s tamamlandı: en iyi epoch %d / %d, süre=%.1f sn", model_name, stopper.best_epoch,
                len(history), duration)
    return ModelResult(
        model_name=model_name,
        model_family=MODEL_FAMILY,
        hyperparameters=hyperparameters,
        feature_names=feature_names,
        predictions_kw=predictions,
        training_duration_sec=duration,
        artifact_path=model_path,
        importances={"permutation": importance},
        extras={"scaler_path": scaler_path, "history": pd.DataFrame(history)},
    )
