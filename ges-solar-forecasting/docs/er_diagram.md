# Veritabanı ER Diyagramı

Şema PostgreSQL 16 + TimescaleDB üzerinde çalışır (`sql/schema.sql`). Zaman serisi tabloları
TimescaleDB **hypertable**'larıdır ve `ts` sütununa göre 30 günlük parçalara (chunk) bölünür.
TimescaleDB kurulu değilse aynı tablolar düz PostgreSQL tablosu olarak oluşturulur.

```mermaid
erDiagram
    plants ||--o{ weather_measurements : "plant_id"
    plants ||--o{ power_generation : "plant_id"
    plants ||--o{ model_runs : "plant_id"
    plants ||--o{ model_predictions : "plant_id"
    plants ||--o{ prediction_logs : "plant_id"
    model_runs ||--o{ model_predictions : "run_id"
    model_runs ||--o{ evaluation_metrics : "run_id"
    model_runs ||--o{ feature_importances : "run_id"
    model_runs |o--o{ prediction_logs : "run_id (opsiyonel)"

    plants {
        int plant_id PK
        varchar plant_code UK
        varchar name
        varchar location
        double latitude
        double longitude
        double elevation_m
        double installed_capacity_mw "MWp"
        double panel_tilt_deg
        double panel_azimuth_deg "180 = güney"
        varchar timezone
    }

    weather_measurements {
        timestamptz ts PK "HYPERTABLE zaman sütunu"
        int plant_id PK, FK
        double shortwave_radiation "GHI, W/m2"
        double direct_normal_irradiance "DNI, W/m2"
        double diffuse_radiation "DHI, W/m2"
        double temperature_2m "C"
        double relative_humidity "%"
        double cloud_cover "%"
        double wind_speed "m/s"
        varchar data_source
    }

    power_generation {
        timestamptz ts PK "HYPERTABLE zaman sütunu"
        int plant_id PK, FK
        double ac_power_kw "hedef değişken"
        double dc_power_kw
        double capacity_factor
        double poa_irradiance_wm2 "yalnızca gecikmeli kullanılır"
        double module_temperature_c "yalnızca gecikmeli kullanılır"
        varchar data_source
    }

    model_runs {
        int run_id PK
        varchar model_name "SARIMAX, XGBoost, LSTM, GRU"
        varchar model_family
        int plant_id FK
        jsonb hyperparameters_json
        jsonb feature_names
        timestamptz train_start
        timestamptz train_end
        timestamptz val_start
        timestamptz val_end
        timestamptz test_start
        timestamptz test_end
        double training_duration_sec
        varchar status "running, completed, failed"
        text artifact_path
    }

    model_predictions {
        timestamptz ts PK "HYPERTABLE zaman sütunu"
        int run_id PK, FK
        int plant_id FK
        varchar split_type "train, val, test"
        double actual_power_kw
        double predicted_power_kw "0 veya pozitif"
        double residual_kw "gerçek - tahmin"
    }

    evaluation_metrics {
        int metric_id PK
        int run_id FK "run_id + split_type benzersiz"
        varchar split_type
        double rmse
        double mae
        double r2
        double nrmse "%"
        double smape "%"
        double daytime_mape "%"
        double mbe
        double skill_score
    }

    feature_importances {
        int run_id PK, FK
        varchar method PK "shap, gain, permutation, gradient"
        varchar feature_name PK
        double importance_score
        double importance_std
        int importance_rank
    }

    prediction_logs {
        bigint log_id PK
        timestamptz requested_at
        timestamptz target_ts
        int plant_id FK
        int run_id FK "NULL olabilir"
        varchar model_name
        varchar mode "manual, forecast, historical"
        jsonb input_features
        double predicted_power_kw
    }
```

## Tablolar

| Tablo | Tür | Birincil anahtar | Açıklama |
|---|---|---|---|
| `plants` | İlişkisel | `plant_id` | Santral meta verisi: konum, kurulu güç (MWp), panel eğimi ve azimutu. |
| `weather_measurements` | **Hypertable** | (`plant_id`, `ts`) | Open-Meteo (ERA5) saatlik meteoroloji: GHI, DNI, DHI, sıcaklık, nem, bulutluluk, rüzgâr. |
| `power_generation` | **Hypertable** | (`plant_id`, `ts`) | Saatlik AC/DC üretim, kapasite faktörü, POA ışınımı ve panel sıcaklığı. |
| `model_runs` | İlişkisel | `run_id` | Eğitim koşusu: model, hiperparametreler (JSONB), Train/Val/Test aralıkları, süre, model dosyası. |
| `model_predictions` | **Hypertable** | (`run_id`, `ts`) | Validation ve Test dönemi saatlik tahminleri ve artıkları. |
| `evaluation_metrics` | İlişkisel | `metric_id` | Koşu × veri bölümü başına RMSE, MAE, R², nRMSE, sMAPE, Daytime-MAPE, MBE, skill. |
| `feature_importances` | İlişkisel | (`run_id`, `method`, `feature_name`) | SHAP, XGBoost kazancı ve permütasyon önem skorları. |
| `prediction_logs` | İlişkisel | `log_id` | Arayüzden alınan canlı ve simülasyon tahminleri (girdiler JSONB). |

## Bütünlük kuralları

- **Hypertable anahtarları:** TimescaleDB'de birincil anahtar zaman sütununu içermek zorundadır. Bu yüzden
  üç zaman serisi tablosunun anahtarında `ts` bulunur.
- **İdempotent yükleme:** (`plant_id`, `ts`) anahtarı sayesinde ETL `ON CONFLICT DO NOTHING` ile tekrar
  çalıştırıldığında yinelenen satır oluşmaz.
- **Kronolojik bölme kısıtı:** `model_runs` üzerindeki `chk_model_runs_chronological` CHECK kısıtı
  Train < Validation < Test sırasını veritabanı düzeyinde zorunlu kılar (veri sızıntısı koruması).
- **Fiziksel kısıtlar:** üretim ve tahmin negatif olamaz; ışınım ≥ 0, bulutluluk ve nem 0–100 aralığındadır.
- **Silme davranışı:** bir santral ya da koşu silindiğinde bağlı kayıtlar `ON DELETE CASCADE` ile silinir.
  `prediction_logs.run_id` ise `SET NULL` olur, böylece tahmin geçmişi korunur.
- **Görünümler:** `v_training_dataset` meteoroloji ile üretimi (`plant_id`, `ts`) üzerinden birleştirir;
  `v_model_leaderboard` her modelin en güncel koşusunu `recency_rank = 1` ile işaretler.
