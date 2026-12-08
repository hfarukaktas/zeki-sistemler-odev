"""GES kısa dönemli enerji üretim tahmini — kaynak kod paketi."""

import sys as _sys
import warnings as _warnings

# macOS: PyTorch ile XGBoost/scikit-learn farklı OpenMP (libomp) kopyaları taşır. torch önce
# yüklenirse XGBoost'un çok iş parçacıklı eğitimi/tahmini segmentation fault ile çöker.
# Proje modülleri her zaman bu paket üzerinden yüklendiği için xgboost burada, torch'tan
# önce yüklenir. Kendi betiklerinizde de torch'tan önce ``import src`` yapın.
if _sys.platform == "darwin":
    if "torch" in _sys.modules and "xgboost" not in _sys.modules:
        _warnings.warn(
            "torch, xgboost'tan önce yüklenmiş: macOS'te OpenMP çakışması nedeniyle XGBoost çökebilir. "
            "torch'tan önce 'import src' yapın.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        try:
            import xgboost as _xgboost  # noqa: F401
        except ImportError:
            pass
