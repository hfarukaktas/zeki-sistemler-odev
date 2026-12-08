-- =============================================================================
-- GES Kısa Dönemli Üretim Tahmini — Örnek SQL Sorguları
--
-- Çalıştırma:  psql -h localhost -U ges_user -d ges_db -f sql/sample_queries.sql
-- (TimescaleDB) işaretli sorgular time_bucket kullanır. Düz PostgreSQL için her birinin
-- altında date_trunc ile yazılmış eşdeğeri yorum satırı olarak verilmiştir.
-- Zaman damgası ts saat sonunu gösterir (değer bir önceki saatin ortalamasıdır).
-- =============================================================================


-- 1) Veri kapsamı: her santral için meteoroloji ve üretim kayıt sayısı ve tarih aralığı
SELECT pl.plant_code,
       pl.installed_capacity_mw,
       COUNT(p.ts)  AS saat_sayisi,
       MIN(p.ts)    AS ilk_kayit,
       MAX(p.ts)    AS son_kayit
FROM plants AS pl
LEFT JOIN power_generation AS p ON p.plant_id = pl.plant_id
GROUP BY pl.plant_id
ORDER BY pl.plant_id;


-- 2) (TimescaleDB) Günlük üretim ve ışınım — Türkiye saatine göre gün sınırı
--    Saatlik veride: enerji (MWh) = Σ kW / 1000, ışınım (kWh/m²) = Σ W/m² / 1000
SELECT time_bucket(INTERVAL '1 day', p.ts, 'Europe/Istanbul') AS gun,
       ROUND((SUM(p.ac_power_kw) / 1000.0)::numeric, 1)       AS enerji_mwh,
       ROUND((MAX(p.ac_power_kw) / 1000.0)::numeric, 1)       AS tepe_guc_mw,
       ROUND((SUM(w.shortwave_radiation) / 1000.0)::numeric, 2) AS isinim_kwh_m2,
       ROUND(AVG(w.cloud_cover)::numeric, 1)                  AS ort_bulutluluk
FROM power_generation AS p
JOIN weather_measurements AS w ON w.plant_id = p.plant_id AND w.ts = p.ts
WHERE p.plant_id = (SELECT plant_id FROM plants WHERE plant_code = 'karapinar')
  AND p.ts >= '2025-07-01' AND p.ts < '2025-07-15'
GROUP BY gun
ORDER BY gun;
-- PostgreSQL eşdeğeri: time_bucket(INTERVAL '1 day', p.ts, 'Europe/Istanbul')
--                   -> date_trunc('day', p.ts, 'Europe/Istanbul')


-- 3) (TimescaleDB) Aylık kapasite faktörü, özgül verim ve performans oranı (PR)
SELECT time_bucket(INTERVAL '1 month', p.ts, 'Europe/Istanbul')               AS ay,
       ROUND((AVG(p.capacity_factor) * 100)::numeric, 1)                      AS kapasite_faktoru_yuzde,
       ROUND((SUM(p.ac_power_kw) / (pl.installed_capacity_mw * 1000))::numeric, 1) AS ozgul_verim_kwh_kwp,
       ROUND((SUM(p.ac_power_kw)
              / NULLIF(SUM(p.poa_irradiance_wm2) / 1000.0 * pl.installed_capacity_mw * 1000, 0))::numeric, 3)
                                                                              AS performans_orani
FROM power_generation AS p
JOIN plants AS pl ON pl.plant_id = p.plant_id
WHERE pl.plant_code = 'karapinar'
GROUP BY ay, pl.installed_capacity_mw
HAVING COUNT(*) >= 24 * 28          -- kısmi ayları (veri sınırları) dışarıda bırak
ORDER BY ay;
-- PostgreSQL eşdeğeri: date_trunc('month', p.ts, 'Europe/Istanbul')


-- 4) Ortalama günlük üretim profili: yerel saate göre ortalama güç ve GHI (mevsim karşılaştırmalı)
SELECT EXTRACT(HOUR FROM p.ts AT TIME ZONE 'Europe/Istanbul')::int AS saat,
       ROUND((AVG(p.ac_power_kw) FILTER (WHERE EXTRACT(MONTH FROM p.ts) IN (6, 7, 8)) / 1000)::numeric, 1)
                                                                    AS yaz_ort_mw,
       ROUND((AVG(p.ac_power_kw) FILTER (WHERE EXTRACT(MONTH FROM p.ts) IN (12, 1, 2)) / 1000)::numeric, 1)
                                                                    AS kis_ort_mw,
       ROUND(AVG(w.shortwave_radiation)::numeric, 0)                AS ort_ghi_wm2
FROM power_generation AS p
JOIN weather_measurements AS w ON w.plant_id = p.plant_id AND w.ts = p.ts
WHERE p.plant_id = (SELECT plant_id FROM plants WHERE plant_code = 'karapinar')
GROUP BY saat
ORDER BY saat;


-- 5) Model karşılaştırması: her modelin en güncel koşusunun Test metrikleri
SELECT model_name,
       ROUND((rmse / 1000)::numeric, 2) AS rmse_mw,
       ROUND((mae / 1000)::numeric, 2)  AS mae_mw,
       ROUND(r2::numeric, 4)            AS r2,
       ROUND(nrmse::numeric, 2)         AS nrmse_yuzde,
       ROUND(skill_score::numeric, 3)   AS skill_24s,
       ROUND(training_duration_sec::numeric, 0) AS egitim_sn
FROM v_model_leaderboard
WHERE split_type = 'test' AND recency_rank = 1
ORDER BY rmse;


-- 6) Aşırı öğrenme kontrolü: aynı koşunun Train / Validation / Test RMSE değerleri yan yana
SELECT r.model_name,
       ROUND((MAX(e.rmse) FILTER (WHERE e.split_type = 'train') / 1000)::numeric, 2) AS train_rmse_mw,
       ROUND((MAX(e.rmse) FILTER (WHERE e.split_type = 'val')   / 1000)::numeric, 2) AS val_rmse_mw,
       ROUND((MAX(e.rmse) FILTER (WHERE e.split_type = 'test')  / 1000)::numeric, 2) AS test_rmse_mw
FROM model_runs AS r
JOIN evaluation_metrics AS e ON e.run_id = r.run_id
WHERE r.run_id IN (SELECT run_id FROM v_model_leaderboard WHERE recency_rank = 1)
GROUP BY r.run_id, r.model_name
ORDER BY test_rmse_mw;


-- 7) En yüksek hata yapılan 10 saat (en iyi model için) ve o saatteki hava koşulları
WITH best AS (
    SELECT run_id, model_name
    FROM v_model_leaderboard
    WHERE split_type = 'test' AND recency_rank = 1
    ORDER BY rmse
    LIMIT 1
)
SELECT b.model_name,
       mp.ts,
       ROUND((mp.actual_power_kw / 1000)::numeric, 1)    AS gercek_mw,
       ROUND((mp.predicted_power_kw / 1000)::numeric, 1) AS tahmin_mw,
       ROUND((mp.residual_kw / 1000)::numeric, 1)        AS artik_mw,
       w.shortwave_radiation                             AS ghi_wm2,
       w.cloud_cover                                     AS bulutluluk
FROM model_predictions AS mp
JOIN best AS b ON b.run_id = mp.run_id
JOIN weather_measurements AS w ON w.plant_id = mp.plant_id AND w.ts = mp.ts
WHERE mp.split_type = 'test'
ORDER BY ABS(mp.residual_kw) DESC
LIMIT 10;


-- 8) Hata analizi: bulutluluk sınıflarına göre modellerin gündüz MAE değeri (MW)
SELECT r.model_name,
       CASE WHEN w.cloud_cover < 20 THEN '1) Açık (<%20)'
            WHEN w.cloud_cover < 60 THEN '2) Parçalı (%20-60)'
            ELSE '3) Kapalı (≥%60)' END                         AS gok_durumu,
       COUNT(*)                                                AS saat,
       ROUND((AVG(ABS(mp.residual_kw)) / 1000)::numeric, 2)    AS mae_mw
FROM model_predictions AS mp
JOIN model_runs AS r ON r.run_id = mp.run_id
JOIN weather_measurements AS w ON w.plant_id = mp.plant_id AND w.ts = mp.ts
WHERE mp.split_type = 'test'
  AND w.shortwave_radiation > 0
  AND r.run_id IN (SELECT run_id FROM v_model_leaderboard WHERE recency_rank = 1)
GROUP BY r.model_name, gok_durumu
ORDER BY gok_durumu, mae_mw;


-- 9) (TimescaleDB) Anomali tespiti: Validation + Test döneminde üretimin en iyi modelin tahmininin
--    %70'inin altında kaldığı saatler, günlere göre gruplanmış (olası arıza / şebeke kısıtlaması).
--    Karapınar verisinde simülatörün eklediği iki arıza olayını (28.07.2025, 12.09.2025) ilk iki sırada bulur.
WITH best AS (
    SELECT run_id FROM v_model_leaderboard
    WHERE split_type = 'test' AND recency_rank = 1
    ORDER BY rmse LIMIT 1
)
SELECT time_bucket(INTERVAL '1 day', mp.ts, 'Europe/Istanbul')                AS gun,
       COUNT(*)                                                               AS supheli_saat,
       MIN(mp.ts)                                                             AS ilk_saat,
       ROUND((SUM(mp.predicted_power_kw - mp.actual_power_kw) / 1000)::numeric, 1) AS kayip_enerji_mwh
FROM model_predictions AS mp
JOIN best AS b ON b.run_id = mp.run_id
WHERE mp.predicted_power_kw > 100000                -- anlamlı üretim beklenen saatler (>100 MW)
  AND mp.actual_power_kw < 0.7 * mp.predicted_power_kw
GROUP BY gun
ORDER BY kayip_enerji_mwh DESC;
-- PostgreSQL eşdeğeri: date_trunc('day', mp.ts, 'Europe/Istanbul')


-- 10) Öznitelik önemi: her model ve yöntem için ilk 5 öznitelik (pencere fonksiyonu)
SELECT model_name, method, importance_rank, feature_name, ROUND(importance_score::numeric, 4) AS skor
FROM (
    SELECT r.model_name, f.method, f.feature_name, f.importance_score, f.importance_rank
    FROM feature_importances AS f
    JOIN model_runs AS r ON r.run_id = f.run_id
    WHERE r.run_id IN (SELECT run_id FROM v_model_leaderboard WHERE recency_rank = 1)
) AS t
WHERE importance_rank <= 5
ORDER BY model_name, method, importance_rank;


-- 11) Canlı tahmin günlüğü: JSONB girdilerinden ışınım ve bulutluluk, gerçekleşen değerle karşılaştırma
SELECT l.log_id,
       l.requested_at,
       l.target_ts,
       l.model_name,
       l.mode,
       (l.input_features ->> 'shortwave_radiation')::numeric AS ghi_wm2,
       (l.input_features ->> 'cloud_cover')::numeric         AS bulutluluk,
       ROUND((l.predicted_power_kw / 1000)::numeric, 1)      AS tahmin_mw,
       ROUND((p.ac_power_kw / 1000)::numeric, 1)             AS gerceklesen_mw
FROM prediction_logs AS l
LEFT JOIN power_generation AS p ON p.plant_id = l.plant_id AND p.ts = l.target_ts
ORDER BY l.requested_at DESC
LIMIT 20;


-- 12) (yalnızca TimescaleDB) Hypertable chunk bilgisi: tablo başına parça sayısı ve zaman aralığı
SELECT hypertable_name,
       COUNT(*)         AS chunk_sayisi,
       MIN(range_start) AS ilk_aralik,
       MAX(range_end)   AS son_aralik
FROM timescaledb_information.chunks
GROUP BY hypertable_name
ORDER BY hypertable_name;
