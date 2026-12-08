"""Tek komutla tüm modelleme hattı: veri -> öznitelikler -> 4 model -> PostgreSQL + artifacts.

Her model için:
  * ``model_runs``          : koşu kaydı (status=running ile açılır, sonunda completed/failed)
  * ``model_predictions``   : Validation ve Test tahminleri (fiziksel kısıt uygulanmış, kW)
  * ``evaluation_metrics``  : train / val / test metrikleri (skill: 24 saat persistence'a göre)
  * ``feature_importances`` : SHAP + gain (XGBoost), permütasyon (SARIMAX, LSTM, GRU)

artifacts/ çıktıları (Streamlit canlı tahmini ve SHAP görselleri için):
  models/<santral>/      sarimax.joblib (parametreler + ölçekleyici), xgboost.json,
                         lstm.pt, lstm_scaler.joblib, gru.pt, gru_scaler.joblib,
                         dataset_meta.json, manifest.json
  shap/                  <santral>_xgboost_shap.npz
  figures/               <santral>_xgboost_shap_{summary,bar,waterfall}.png
  reports/               <santral>_model_comparison.csv/.json, eğitim geçmişleri

Kullanım (proje kökünden):
    python -m src.models.train_all
    python -m src.models.train_all --plant karapinar --models xgboost lstm
    python -m src.models.train_all --quick            # hızlı duman testi
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR, SHAP_DIR, settings
from src.db import database as db
from src.features.engineering import SPLITS, ForecastDataset, prepare_dataset
from src.models.arima_model import train_sarimax
from src.models.metrics import ModelResult, apply_physical_constraints, evaluate_forecast
from src.models.rnn_models import RecurrentConfig, train_recurrent
from src.models.xgboost_model import train_xgboost

logger = logging.getLogger(__name__)

MODEL_KEYS: tuple[str, ...] = ("sarimax", "xgboost", "lstm", "gru")
MODEL_INFO: dict[str, tuple[str, str]] = {
    "sarimax": ("SARIMAX", "statistical"),
    "xgboost": ("XGBoost", "tree_ensemble"),
    "lstm": ("LSTM", "deep_learning"),
    "gru": ("GRU", "deep_learning"),
}


def _relative(path: Path | str) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return _relative(value)
    return str(value)


def persistence_forecast(dataset: ForecastDataset, index: pd.DatetimeIndex, lag_hours: int) -> np.ndarray:
    """Persistence referansı: ``lag_hours`` saat önceki üretim (aynı fiziksel kısıtlarla)."""
    rows = dataset.frame.loc[index]
    return apply_physical_constraints(rows[f"power_lag_{lag_hours}h"].to_numpy(), rows["shortwave_radiation"].to_numpy(),
                                      dataset.capacity_kw)


def evaluate_baselines(dataset: ForecastDataset) -> pd.DataFrame:
    rows = []
    for lag in (1, 24):
        for split in ("val", "test"):
            index = dataset.timestamps(split)
            pred = persistence_forecast(dataset, index, lag)
            metrics = evaluate_forecast(dataset.frame.loc[index, "ac_power_kw"], pred, dataset.capacity_kw,
                                        persistence_forecast(dataset, index, 24))
            rows.append({"model": f"Persistence-{lag}h", "split": split, **metrics})
    return pd.DataFrame(rows)


def build_trainers(args: argparse.Namespace, plant_dir: Path) -> dict[str, Callable[[ForecastDataset], ModelResult]]:
    rnn_common = {
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "permutation_repeats": args.permutation_repeats,
        "random_state": args.seed,
    }
    return {
        "sarimax": lambda ds: train_sarimax(ds, plant_dir, max_train_hours=args.sarimax_max_train_hours,
                                            permutation_repeats=args.permutation_repeats, random_state=args.seed),
        "xgboost": lambda ds: train_xgboost(ds, plant_dir, SHAP_DIR, FIGURES_DIR, n_iter=args.xgb_iter,
                                            cv_splits=args.cv_splits, random_state=args.seed),
        "lstm": lambda ds: train_recurrent(ds, plant_dir, RecurrentConfig(cell="lstm", **rnn_common)),
        "gru": lambda ds: train_recurrent(ds, plant_dir, RecurrentConfig(cell="gru", **rnn_common)),
    }


def persist_result(run_id: int, dataset: ForecastDataset, result: ModelResult) -> dict[str, dict[str, float]]:
    """Tahmin, metrik ve önemleri DB'ye yazar; koşuyu ``completed`` olarak kapatır."""
    plant_id = int(dataset.plant["plant_id"])
    metrics_by_split: dict[str, dict[str, float]] = {}
    for split in SPLITS:
        pred = result.predictions_kw.get(split)
        if pred is None or pred.empty:
            continue
        if not np.isfinite(pred.to_numpy()).all() or (pred < 0).any():
            raise ValueError(f"{result.model_name} {split} tahminlerinde NaN/negatif değer var.")
        actual = dataset.frame.loc[pred.index, "ac_power_kw"]
        reference = persistence_forecast(dataset, pred.index, 24)
        metrics = evaluate_forecast(actual, pred, dataset.capacity_kw, reference)
        db.upsert_metrics(run_id, split, metrics)
        metrics_by_split[split] = metrics
        if split in ("val", "test"):
            frame = pd.DataFrame({"ts": pred.index, "actual_power_kw": actual.to_numpy(),
                                  "predicted_power_kw": pred.to_numpy()})
            db.insert_predictions(run_id, plant_id, frame, split_type=split)

    for method, table in result.importances.items():
        db.insert_feature_importances(run_id, table, method)

    # Gerçekte kullanılan eğitim aralığı (RNN pencere ısınması / SARIMAX tahmin penceresi) farklı olabilir.
    train_pred = result.predictions_kw.get("train")
    if train_pred is not None and not train_pred.empty:
        db.execute(
            "UPDATE model_runs SET train_start = :start, train_end = :end, n_train = :n WHERE run_id = :run_id",
            {"start": train_pred.index[0].to_pydatetime(), "end": train_pred.index[-1].to_pydatetime(),
             "n": int(len(train_pred)), "run_id": run_id},
        )
    db.complete_model_run(
        run_id,
        result.training_duration_sec,
        status="completed",
        artifact_path=_relative(result.artifact_path),
        hyperparameters=result.hyperparameters,
    )
    return metrics_by_split


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    db.wait_for_db(timeout_sec=args.wait)
    db.init_schema()
    plant = db.get_plant(plant_code=args.plant)
    plant_id = int(plant["plant_id"])
    if args.clean_previous:
        selected = {MODEL_INFO[k][0] for k in args.models}
        previous = db.get_model_runs(plant_id)
        previous = previous[previous["model_name"].isin(selected)]
        for run_id in previous["run_id"]:
            db.delete_model_run(int(run_id))
        logger.info("Seçilen modellerin önceki %d koşusu silindi: %s", len(previous), ", ".join(sorted(selected)))

    dataset = prepare_dataset(plant_id=plant_id)
    plant_dir = MODELS_DIR / args.plant
    for directory in (plant_dir, SHAP_DIR, FIGURES_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    (plant_dir / "dataset_meta.json").write_text(
        json.dumps(dataset.metadata(), ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )

    print(f"\n=== Veri seti: {plant['name']} (kurulu güç {dataset.capacity_kw / 1000:.0f} MWp) ===")
    print(dataset.describe_splits().to_string(index=False))
    for note in dataset.notes:
        print("Not:", note)

    trainers = build_trainers(args, plant_dir)
    split_info = dataset.split_info()
    feature_sets = {
        "sarimax": list(dataset.sarimax_exog),
        "xgboost": list(dataset.feature_names),
        "lstm": list(dataset.sequence_feature_names),
        "gru": list(dataset.sequence_feature_names),
    }
    manifest_path = plant_dir / "manifest.json"
    previous_models = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("models", {}) if manifest_path.exists() else {}
    )
    manifest: dict[str, Any] = {
        "plant_code": args.plant,
        "plant_id": plant_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_meta": _relative(plant_dir / "dataset_meta.json"),
        "models": previous_models,  # yalnızca bu oturumda eğitilen modellerin kayıtları güncellenir
    }
    session: dict[str, dict[str, Any]] = {}

    for key in args.models:
        model_name, family = MODEL_INFO[key]
        print(f"\n--- {model_name} eğitiliyor ---", flush=True)
        run_id = db.create_model_run(
            model_name, plant_id, hyperparameters={}, splits=split_info, feature_names=feature_sets[key],
            model_family=family, notes="quick" if args.quick else None,
        )
        try:
            result = trainers[key](dataset)
            metrics = persist_result(run_id, dataset, result)
        except Exception as exc:  # bir modelin hatası diğerlerini durdurmamalı
            logger.exception("%s başarısız oldu", model_name)
            db.complete_model_run(run_id, None, status="failed", notes=f"{type(exc).__name__}: {exc}")
            continue
        session[model_name] = {"run_id": run_id, "result": result, "metrics": metrics}
        manifest["models"][model_name] = {
            "run_id": run_id,
            "model_family": family,
            "artifact_path": _relative(result.artifact_path),
            "feature_names": result.feature_names,
            **{k: _relative(v) for k, v in result.extras.items() if isinstance(v, Path)},
        }
        if "figures" in result.extras:
            manifest["models"][model_name]["figures"] = {k: _relative(v) for k, v in result.extras["figures"].items()}
        if isinstance(result.extras.get("history"), pd.DataFrame):
            result.extras["history"].to_csv(REPORTS_DIR / f"{args.plant}_{key}_history.csv", index=False)
        if isinstance(result.extras.get("cv_results"), pd.DataFrame):
            result.extras["cv_results"].to_csv(REPORTS_DIR / f"{args.plant}_xgboost_cv_results.csv", index=False)
        print(f"{model_name}: run_id={run_id}, süre={result.training_duration_sec:.1f} sn, "
              f"test RMSE={metrics['test']['rmse'] / 1000:.2f} MW", flush=True)

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )

    # Adil karşılaştırma kontrolü: tüm modellerin Test zaman damgaları aynı olmalı.
    test_indexes = {name: info["result"].predictions_kw["test"].index for name, info in session.items()}
    reference_index = dataset.timestamps("test")
    for name, index in test_indexes.items():
        if not index.equals(reference_index):
            raise RuntimeError(f"{name} Test zaman damgaları ortak Test setiyle aynı değil.")

    comparison = build_comparison(dataset)
    stem = REPORTS_DIR / f"{args.plant}_model_comparison"
    comparison.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".json").write_text(
        json.dumps({"generated_at": manifest["created_at"], "plant": args.plant, "split": dataset.split_info(),
                    "rows": comparison.to_dict(orient="records")}, ensure_ascii=False, indent=2,
                   default=_json_default),
        encoding="utf-8",
    )
    print_comparison(comparison)
    return {"dataset": dataset, "session": session, "comparison": comparison, "manifest": manifest}


def build_comparison(dataset: ForecastDataset) -> pd.DataFrame:
    """Test seti karşılaştırması: her modelin en güncel tamamlanmış koşusu (DB) + referans modeller.

    Gündüz RMSE şemada sütun olmadığı için DB'deki Test tahminlerinden yeniden hesaplanır.
    Tüm koşuların Test zaman damgalarının ortak Test setiyle aynı olduğu doğrulanır.
    """
    board = db.get_leaderboard("test", int(dataset.plant["plant_id"]), latest_only=True).copy()
    reference_index = dataset.timestamps("test")
    daytime_rmse = {}
    for run_id in board["run_id"]:
        preds = db.get_predictions([int(run_id)], split_type="test").set_index("ts").sort_index()
        if not pd.DatetimeIndex(preds.index).equals(reference_index):
            raise RuntimeError(f"run_id={run_id} Test zaman damgaları ortak Test setiyle aynı değil.")
        daytime_rmse[run_id] = evaluate_forecast(preds["actual_power_kw"], preds["predicted_power_kw"],
                                                 dataset.capacity_kw)["daytime_rmse"]
    board["daytime_rmse"] = board["run_id"].map(daytime_rmse)
    board["kind"] = "model"
    baselines = evaluate_baselines(dataset)
    baselines = baselines[baselines["split"] == "test"].rename(columns={"model": "model_name"})
    baselines["kind"] = "referans"
    columns = ["model_name", "kind", "run_id", "rmse", "mae", "r2", "nrmse", "daytime_rmse", "mbe", "smape",
               "daytime_mape", "skill_score", "n_samples", "training_duration_sec"]
    table = pd.concat([board, baselines], ignore_index=True).reindex(columns=columns)
    return table.sort_values(["kind", "rmse"]).reset_index(drop=True)


def print_comparison(table: pd.DataFrame) -> None:
    view = pd.DataFrame(
        {
            "Model": table["model_name"],
            "RMSE (MW)": table["rmse"] / 1000,
            "MAE (MW)": table["mae"] / 1000,
            "R²": table["r2"],
            "nRMSE (%)": table["nrmse"],
            "Gündüz RMSE (MW)": table["daytime_rmse"] / 1000,
            "MBE (MW)": table["mbe"] / 1000,
            "sMAPE (%)": table["smape"],
            "Gündüz MAPE (%)": table["daytime_mape"],
            "Skill (24s)": table["skill_score"],
            "Süre (sn)": table["training_duration_sec"],
        }
    )
    print("\n=== Test seti karşılaştırması (skill: 24 saat persistence'a göre) ===")
    print(view.to_string(index=False, float_format=lambda v: f"{v:,.3f}", na_rep="—"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GES üretim tahmini: 4 modeli eğit, DB'ye ve artifacts/ klasörüne yaz")
    parser.add_argument("--plant", default=settings.default_plant_code, help="Santral kodu (plants.plant_code)")
    parser.add_argument("--models", nargs="+", choices=MODEL_KEYS, default=list(MODEL_KEYS))
    parser.add_argument("--quick", action="store_true", help="Hızlı duman testi (az iterasyon/epoch)")
    parser.add_argument("--xgb-iter", type=int, default=30, help="RandomizedSearchCV aday sayısı")
    parser.add_argument("--cv-splits", type=int, default=4, help="TimeSeriesSplit katman sayısı")
    parser.add_argument("--epochs", type=int, default=100, help="LSTM/GRU en fazla epoch")
    parser.add_argument("--patience", type=int, default=8, help="EarlyStopping sabrı (epoch)")
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--sarimax-max-train-hours", type=int, default=None,
                        help="SARIMAX parametrelerini Train'in son N saatinde kestir (varsayılan: tüm Train)")
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--clean-previous", action="store_true",
                        help="Seçilen modellerin bu santraldeki önceki koşularını sil")
    parser.add_argument("--wait", type=float, default=30.0, metavar="SN")
    args = parser.parse_args(argv)
    if args.quick:
        args.xgb_iter, args.cv_splits, args.epochs, args.patience = 3, 2, 2, 2
        args.permutation_repeats = 1
        args.sarimax_max_train_hours = args.sarimax_max_train_hours or 24 * 30

    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    started = time.perf_counter()
    try:
        output = run_pipeline(args)
    except (ConnectionError, LookupError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    failed = set(MODEL_INFO[k][0] for k in args.models) - set(output["session"])
    print(f"\nToplam süre: {time.perf_counter() - started:.0f} sn"
          + (f" | BAŞARISIZ: {', '.join(sorted(failed))}" if failed else ""))
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
