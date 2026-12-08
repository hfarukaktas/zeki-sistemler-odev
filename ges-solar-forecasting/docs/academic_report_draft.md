# Güneş Enerjisi Santralleri için Veritabanı Tabanlı Kısa Dönemli Üretim Tahmini: İstatistiksel, Ağaç Tabanlı ve Yinelemeli Sinir Ağı Modellerinin Karşılaştırılması

# Database-Driven Short-Term Power Forecasting for Solar Power Plants: A Comparison of Statistical, Tree-Based and Recurrent Neural Network Models

**Yazar Adı Soyadı**
Bölüm, Üniversite, Şehir, Türkiye
e-posta

---

**Özet**—Bu çalışmada, güneş enerjisi santralleri (GES) için saatlik AC üretimi 1 saat önceden tahmin eden, uçtan uca ve veritabanı tabanlı bir sistem geliştirilmiştir. Konya Karapınar YEKA GES (1350 MWp) koordinatları için Open-Meteo arşivinden 2024–2025 dönemine ait 17.544 saatlik ERA5 meteoroloji verisi çekilmiş; santral üretimi güneş geometrisi, Hay-Davies transpozisyonu, Faiman hücre sıcaklığı ve PVWatts inverter modelinden oluşan fiziksel bir modelle üretilmiştir. Tüm veriler PostgreSQL/TimescaleDB üzerinde ilişkisel ve zaman serisi tablolarından oluşan bir şemada saklanmış; modelleme, değerlendirme ve arayüz yalnızca SQL üzerinden yürütülmüştür. Kronolojik %70/%15/%15 bölmesi ve sızıntı testleriyle SARIMAX, XGBoost, LSTM ve GRU modelleri karşılaştırılmıştır. Test döneminde en iyi sonucu GRU vermiştir (RMSE 19,84 MW, nRMSE %1,47, gündüz RMSE 30,90 MW, 24 saatlik persistence modeline göre beceri skoru 0,853). SHAP analizi tahminlerde en belirleyici değişkenin yatay toplam ışınım (GHI) olduğunu göstermiştir. Hedef değişkenin modellerle aynı meteoroloji verisinden simüle edilmesi nedeniyle bulunan hata düzeyleri iyimserdir; gerçek santral verisinde hataların daha yüksek olması beklenir.

**Anahtar Kelimeler**—güneş enerjisi tahmini, zaman serisi, TimescaleDB, XGBoost, LSTM, GRU, SARIMAX, SHAP

**Abstract**—This study presents an end-to-end, database-driven system that forecasts the hourly AC output of a solar power plant one hour ahead. Hourly ERA5 weather data for 2024–2025 (17,544 hours) were retrieved from the Open-Meteo archive for the Konya Karapınar solar plant (1350 MWp), and plant output was generated with a physical PV model (solar geometry, Hay-Davies transposition, Faiman cell temperature, PVWatts inverter). All data are stored in a PostgreSQL/TimescaleDB schema, and modelling, evaluation and the user interface access data only through SQL. SARIMAX, XGBoost, LSTM and GRU models were compared on a chronological 70/15/15 split with explicit leakage tests. GRU achieved the best test performance (RMSE 19.84 MW, nRMSE 1.47%, daytime RMSE 30.90 MW, skill score 0.853 against 24-hour persistence). SHAP analysis identified global horizontal irradiance as the dominant predictor. Because the target was simulated from the same weather inputs, the reported errors should be read as an upper bound on attainable accuracy.

**Keywords**—solar power forecasting, time series, TimescaleDB, XGBoost, LSTM, GRU, SARIMAX, SHAP

---

## I. GİRİŞ

Türkiye'nin kurulu güneş gücü hızla artmakta, bu da şebeke dengeleme ve piyasa tekliflerinde kısa vadeli üretim tahminini kritik hale getirmektedir. Fotovoltaik (PV) üretim, bulutluluk ve atmosferik koşullar nedeniyle saatten saate değişkendir; tahmin hataları dengesizlik maliyetine dönüşür [1], [2].

Literatürde PV tahmini için istatistiksel (ARIMA ailesi) [3], ağaç tabanlı topluluk (XGBoost) [4] ve derin öğrenme (LSTM, GRU) [5], [6] yaklaşımları yaygın olarak kullanılmaktadır. Ancak öğrenci ve araştırma projelerinde veri çoğunlukla statik dosyalardan okunmakta, veri sızıntısı ve değerlendirme protokolü yeterince denetlenmemektedir.

Bu çalışmanın katkıları şunlardır:
1. Ham veriden tahmin günlüğüne kadar tüm akışın PostgreSQL/TimescaleDB üzerinde, idempotent ve SQL tabanlı yürütüldüğü bir mimari.
2. Türkiye'ye özgü (Konya Karapınar) güncel ERA5 verisi ve pvlib [7] ile doğrulanmış fiziksel PV üretim modeli.
3. Aynı bilgi kısıtı ve aynı test satırları üzerinde dört modelin sızıntısız karşılaştırılması.
4. SHAP [8], [9] ve permütasyon önemiyle açıklanabilirlik ve SQL ile anomali tespiti.

## II. VERİ SETİ VE VERİTABANI MİMARİSİ

### A. Meteorolojik Veri

Santral koordinatları (yaklaşık 37,75°K, 33,55°D) için Open-Meteo Historical Weather API [10] üzerinden ERA5 tabanlı [11] saatlik GHI, DNI, DHI, 2 m sıcaklık, bağıl nem, bulutluluk ve 10 m rüzgâr hızı çekilmiştir (01.01.2024–31.12.2025, 17.544 saat, eksik değer yok). Işınım değerleri bir önceki saatin ortalaması olduğundan zaman damgası saat sonunu gösterir; güneş geometrisi aralık ortasında (ts − 30 dk) hesaplanmıştır.

### B. Fiziksel PV Üretim Modeli

Gerçek santral SCADA verisi erişilebilir olmadığından üretim, PVWatts yaklaşımına dayalı fiziksel bir modelle üretilmiştir. Güneş konumu NOAA/Spencer serileriyle [12] hesaplanmış, panel düzlemi ışınımı (POA) Hay-Davies modeliyle [13] elde edilmiştir:

$$G_{POA} = DNI\cos\theta + DHI\left[A R_b + (1-A)\frac{1+\cos\beta}{2}\right] + GHI\,\rho\,\frac{1-\cos\beta}{2}$$

Burada $A = DNI/I_0$ anizotropi indeksi, $R_b = \cos\theta / \cos\theta_z$, $\beta = 30°$ panel eğimi ve $\rho = 0{,}2$ albedodur. Hücre sıcaklığı Faiman modeliyle [14], DC güç ve inverter verimi PVWatts denklemleriyle [15] hesaplanmıştır:

$$T_c = T_a + \frac{G_{POA}}{U_0 + U_1 v}, \qquad P_{DC} = P_{DC0}\,\frac{G_{eff}}{1000}\left[1 + \gamma\,(T_c - 25)\right]$$

($U_0 = 25$, $U_1 = 6{,}84$, $\gamma = -0{,}0037$/°C, DC/AC oranı 1,2.) Gerçekçilik için DC kayıplar, mevsimsel kirlenme, yıllık %0,5 degradasyon, bulutluluğa bağlı ve saatten saate korelasyonlu (AR(1), $\phi = 0{,}7$) alt-saatlik ışınım değişkenliği, rastgele arıza olayları ve sayaç gürültüsü eklenmiştir. Gece (GHI = 0) üretim fiziksel olarak sıfırdır.

Model bileşenleri pvlib [7] referans uygulamasıyla karşılaştırılmıştır: güneş zenit açısı farkı en fazla 0,55° (RMSE 0,23°), IAM ve inverter çıktıları özdeş, Faiman sıcaklığı farkı 0,005 °C'dir. Üretilen seri 2024 ve 2025 için sırasıyla 1800 ve 1803 kWh/kWp özgül verim, %20,5 kapasite faktörü ve 0,82/0,81 performans oranı vermiştir; bu değerler Konya bölgesi için gerçekçidir.

### C. Veritabanı Mimarisi

Şema sekiz tablodan oluşur (Şekil 1; ayrıntı: `docs/er_diagram.md`). `weather_measurements`, `power_generation` ve `model_predictions` TimescaleDB hypertable'larıdır ve 30 günlük parçalara bölünür. `plants`, `model_runs`, `evaluation_metrics`, `feature_importances` ve `prediction_logs` ilişkisel tablolardır. Bütünlük kısıtları şunlardır:
- (`plant_id`, `ts`) birincil anahtarı ile `ON CONFLICT DO NOTHING` sayesinde ETL tekrar çalıştırıldığında yinelenen satır oluşmaz.
- `model_runs` üzerindeki bir CHECK kısıtı Train < Validation < Test sırasını veritabanı düzeyinde zorunlu kılar.
- Tahminlerin negatif olmaması yine CHECK kısıtıyla güvence altındadır.

Günlük ve aylık özetler `time_bucket` fonksiyonuyla Türkiye saatine göre hesaplanır (`sql/sample_queries.sql`).

**Şekil 1.** Veritabanı ER diyagramı (`docs/er_diagram.md`).

## III. YÖNTEM

### A. Problem Tanımı ve Bilgi Kısıtı

Hedef, $t$ saatinin AC üretimidir. Tüm modeller aynı bilgi kısıtına uyar:
- $t$ saatinin meteorolojisi kullanılır. Gerçek işletmede bu, sayısal hava tahmini (NWP) ile sağlanır; burada ERA5 kullanıldığından "mükemmel hava tahmini" varsayımı geçerlidir.
- Santral ölçümleri yalnızca $t-1$ ve öncesinden alınır.

Hedef kurulu güce bölünerek kapasite faktörüne normalize edilmiştir.

### B. Öznitelik Mühendisliği ve Sızıntı Önlemleri

Öznitelikler dört gruptan oluşur:
- **Meteoroloji (7):** hedef saatin GHI, DNI, DHI, sıcaklık, nem, bulutluluk ve rüzgâr değerleri.
- **Güneş geometrisi (3):** cos(zenit), atmosfer dışı yatay ışınım ve berraklık indeksi.
- **Döngüsel zaman (6):** saat, yılın günü ve ay için sin/cos kodlaması.
- **Geçmiş (10):** üretimin 1, 2, 24 ve 48 saat gecikmeleri; GHI, POA ve panel sıcaklığının 1 saat gecikmeleri; 3 saatlik hareketli ortalama, 6 saatlik standart sapma ve 24 saatlik maksimum.

Hareketli istatistikler `shift(1)` uygulanmış seri üzerinden hesaplanır. Aynı saatin üretim, POA ve panel sıcaklığı değerleri bir izin listesi ve assertion ile yasaklanmıştır. Bir test, $t$ saatinin üretimi değiştirildiğinde $t$'nin özniteliklerinin değişmediğini doğrular. Bölme kronolojiktir (Tablo I) ve ölçekleyiciler yalnızca Train satırlarında fit edilir.

**TABLO I. Kronolojik Veri Bölmesi**

| Bölüm | Dönem | Saat | Ort. güç (MW) |
|---|---|---|---|
| Train | 03.01.2024 – 27.05.2025 | 12.247 | 274,4 |
| Validation | 27.05.2025 – 13.09.2025 | 2.624 | 328,4 |
| Test | 13.09.2025 – 01.01.2026 | 2.625 | 241,7 |

### C. Modeller

- **SARIMAX** [3], [16]: SARIMAX(2,0,1)(1,0,0)$_{24}$ ve sabit terim. Eksojen değişkenler GHI, DNI, DHI, sıcaklık, bulutluluk ve cos(zenit)'tir. Parametreler yalnızca Train'de kestirilir. Validation/Test tahminleri, sabit parametrelerle Kalman filtresinin 1 adım ileri tahminleridir; böylece model de $t-1$'e kadarki üretimi kullanır.
- **XGBoost** [4]: 26 tablo özniteliği kullanılır. Train içinde `TimeSeriesSplit` (4 katman) ile 30 adaylı `RandomizedSearchCV` yapılmış, ağaç sayısı Validation üzerinde erken durdurmayla belirlenmiştir. Seçilen değerler: max_depth = 6, öğrenme oranı = 0,19, subsample = 0,82, colsample = 0,59, min_child_weight = 17, 339 ağaç.
- **LSTM** [5] **ve GRU** [6]: geçmiş 24 saatlik pencere → 1 saat ileri tahmin; her adımda 18 öznitelik bulunur. Mimari 2 katmanlı, 64 gizli birimli, dropout 0,2'dir. Eğitimde AdamW (öğrenme oranı $10^{-3}$), ReduceLROnPlateau ve en iyi ağırlıkları geri yükleyen EarlyStopping (sabır 8) kullanılmıştır; en iyi epoch LSTM için 51, GRU için 71'dir.

Tüm tahminlere fiziksel kısıt uygulanır: negatif değerler 0'a kırpılır, GHI = 0 iken tahmin 0'dır ve tahmin kurulu gücü aşamaz.

### D. Değerlendirme Metrikleri

RMSE, MAE, R², nRMSE (kurulu güce göre, %), MBE, sMAPE ve Daytime-MAPE kullanılmıştır. Yüzde metrikleri yalnızca gündüz saatlerinde (üretim > kurulu gücün %5'i) hesaplanır. Beceri skoru 24 saatlik persistence modeline göre tanımlanmıştır:

$$\text{nRMSE} = \frac{\text{RMSE}}{P_{kurulu}} \times 100, \qquad SS = 1 - \frac{\text{RMSE}_{model}}{\text{RMSE}_{persistence}}$$

## IV. DENEYSEL SONUÇLAR

### A. Deney Düzeneği

Deneyler Python 3.13, PyTorch, XGBoost 3.0, statsmodels 0.14 ve 14 çekirdekli bir Apple Silicon CPU üzerinde, sabit tohum (42) ile yapılmıştır. Eğitim süreleri SARIMAX için 140 s, XGBoost için 12 s, LSTM için 108 s ve GRU için 125 s'dir. Tüm koşu, tahmin, metrik ve öznitelik önemi kayıtları veritabanına yazılmıştır.

### B. Test Seti Sonuçları

**TABLO II. Test Seti Karşılaştırması (2.625 saat)**

| Model | RMSE (MW) | MAE (MW) | R² | nRMSE (%) | Gündüz RMSE (MW) | MBE (MW) | sMAPE (%) | Skill |
|---|---|---|---|---|---|---|---|---|
| **GRU** | **19,84** | **9,10** | **0,997** | **1,47** | **30,90** | −1,87 | 4,68 | **0,853** |
| LSTM | 20,89 | 9,73 | 0,997 | 1,55 | 32,00 | −1,92 | 4,60 | 0,845 |
| XGBoost | 23,27 | 10,55 | 0,996 | 1,72 | 36,84 | −1,96 | 5,52 | 0,828 |
| SARIMAX | 31,17 | 14,91 | 0,992 | 2,31 | 48,70 | −4,57 | 7,75 | 0,769 |
| Persistence-24s | 135,11 | 52,64 | 0,855 | 10,01 | 212,39 | 2,35 | 27,45 | 0 |
| Persistence-1s | 136,67 | 78,30 | 0,852 | 10,12 | 205,47 | −0,54 | 51,49 | −0,012 |

Yinelemeli ağlar en düşük hatayı vermiş, GRU daha az parametre ve daha kararlı eğitimle LSTM'yi az farkla geçmiştir. XGBoost, eğitim süresinin yaklaşık onda biriyle rekabetçi kalmıştır. SARIMAX'ın doğrusal yapısı, özellikle düşük güneş açılı kış saatlerinde sistematik fazla tahmine yol açmıştır (MBE −4,57 MW). Persistence modellerinin zayıflığı, saatlik veride gün içi yükseliş ve düşüşün yakalanamamasından kaynaklanır.

Gece saatleri (test setinin yaklaşık %53'ü) hem gerçekte hem tahminde sıfır olduğundan, tüm saatler üzerinden hesaplanan RMSE ve R² iyimserdir. Gündüz RMSE modeller arasındaki farkı daha net gösterir: GRU 30,9 MW, SARIMAX 48,7 MW.

### C. Hata Analizi

Bulutluluk sınıflarına göre gündüz MAE değerleri Tablo III'tedir. En büyük hatalar parçalı bulutlu saatlerde görülmüştür; bu, simülasyondaki alt-saatlik değişkenliğin bulutluluk %50 civarında en yüksek olmasıyla tutarlıdır. Train/Validation/Test RMSE karşılaştırması XGBoost'ta hafif aşırı öğrenme (19,0 / 21,8 / 23,3 MW), yinelemeli ağlarda ise belirgin aşırı öğrenme olmadığını (GRU 24,8 / 20,8 / 19,8 MW) göstermiştir.

**TABLO III. Gök Durumuna Göre Gündüz MAE (MW, Test)**

| Gök durumu | Saat | GRU | LSTM | XGBoost | SARIMAX |
|---|---|---|---|---|---|
| Açık (<%20) | 640 | 14,13 | 15,80 | 16,43 | 24,98 |
| Parçalı (%20–60) | 180 | 39,54 | 41,44 | 41,87 | 47,19 |
| Kapalı (≥%60) | 412 | 18,74 | 19,32 | 23,44 | 35,56 |

Basit bir SQL kuralı, üretimin en iyi modelin tahmininin %70'inin altında kaldığı saatleri işaretleyerek anomali tespiti yapar. Bu kural, Validation ve Test dönemine eklenen iki arıza olayının (28.07.2025 ve 12.09.2025) ikisini de en yüksek kayıp enerjili iki gün olarak bulmuştur.

### D. Sınırlılıklar

1. **Sentetik hedef:** Üretim, modellerin aldığı ERA5 verisinden simüle edildiği için kalan hata büyük ölçüde simülatörün eklediği gürültüden gelir. %1,5 düzeyindeki nRMSE bu nedenle iyimserdir (gerçek santralde hatanın daha yüksek olması beklenir) ve gerçek santral çalışmalarıyla [2] doğrudan kıyaslanamaz. GRU/LSTM'de en önemli özniteliğin $t-1$ üretimi olması, bu modellerin simülasyondaki korelasyonlu değişkenlik terimini öğrendiğini düşündürmektedir.
2. **Mükemmel hava tahmini:** Gerçek bir NWP tahmini kullanılmadığından, işletmedeki hava tahmini hatası modellere yansımamıştır.
3. **Mevsimsel kayma:** Test dönemi düşük üretim mevsimine denk gelir. Hiperparametre araması doğru biçimde Train ve Validation üzerinde yapılmış olsa da, Validation (yaz) ile Test (sonbahar–kış) arasındaki fark sonuçları etkileyebilir.

## V. AÇIKLANABİLİRLİK (SHAP)

XGBoost için TreeExplainer [9] ile Test setinde SHAP değerleri hesaplanmıştır. SHAP değerlerinin toplamı tahmini en fazla $9 \cdot 10^{-7}$ hatayla verir. Global önem sıralaması (ortalama |SHAP|) şöyledir: GHI (181 MW), berraklık indeksi (29,5 MW), atmosfer dışı ışınım (24,7 MW), DNI (23,6 MW) ve $t-1$ üretimi (20,3 MW) (Şekil 2). XGBoost kazanç ölçütünde GHI'nın payı %77'dir.

Örnek bir saat için (12.12.2025 11:00, GHI = 340 W/m²) tahmin 714 MW'tır ve ortalama tahmin 276 MW'tır. Bu farkın +248 MW'ı GHI'dan gelir. Önceki saatlerdeki yüksek üretim değişkenliği (6 saatlik standart sapma) ise tahmini −52 MW düşürmüştür (Şekil 3).

LSTM ve GRU için permütasyon önemi (RMSE artışı) en yüksek değeri $t-1$ üretiminde vermiştir: GRU'da 162 MW, ardından GHI ve DNI. SARIMAX'ta ise GHI (193 MW) ve DNI (47 MW) baskındır. Tüm modeller fiziksel beklentiyle uyumlu biçimde ışınım değişkenlerine dayanmaktadır.

![Şekil 2](../artifacts/figures/karapinar_xgboost_shap_summary.png)

**Şekil 2.** XGBoost SHAP özet grafiği (Test seti, etki MW cinsinden).

![Şekil 3](../artifacts/figures/karapinar_xgboost_shap_waterfall.png)

**Şekil 3.** Örnek bir saat için SHAP waterfall grafiği.

## VI. SONUÇ

Bu çalışmada GES saatlik üretim tahmini için veriden arayüze kadar SQL tabanlı, tekrarlanabilir bir sistem geliştirilmiştir. Sızıntısız ve aynı bilgi kısıtı altında yapılan karşılaştırmada GRU en iyi sonucu vermiştir: test nRMSE %1,47, 24 saatlik persistence'a göre beceri 0,853. XGBoost, düşük eğitim maliyeti ve SHAP ile doğrudan açıklanabilirliği sayesinde pratik bir alternatif olarak öne çıkmıştır. Streamlit arayüzü veritabanı gezgini, model karşılaştırması, canlı tahmin ve SHAP görselleştirmesi sunmaktadır.

Gelecek çalışmalarda şunlar hedeflenmektedir:
- gerçek santral SCADA verisinin kullanılması,
- ERA5 yerine gerçek NWP tahminleriyle değerlendirme yapılması,
- çok adımlı (gün öncesi) tahmin ve olasılıksal tahmin aralıklarının eklenmesi.

## KAYNAKÇA

[1] J. Antonanzas, N. Osorio, R. Escobar, R. Urraca, F. J. Martinez-de-Pison ve F. Antonanzas-Torres, "Review of photovoltaic power forecasting," *Solar Energy*, c. 136, ss. 78–111, 2016.

[2] D. Yang vd., "Verification of deterministic solar forecasts," *Solar Energy*, c. 210, ss. 20–37, 2020.

[3] G. E. P. Box, G. M. Jenkins, G. C. Reinsel ve G. M. Ljung, *Time Series Analysis: Forecasting and Control*, 5. baskı. Hoboken, NJ, ABD: Wiley, 2015.

[4] T. Chen ve C. Guestrin, "XGBoost: A scalable tree boosting system," *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, ss. 785–794.

[5] S. Hochreiter ve J. Schmidhuber, "Long short-term memory," *Neural Computation*, c. 9, sy. 8, ss. 1735–1780, 1997.

[6] K. Cho vd., "Learning phrase representations using RNN encoder-decoder for statistical machine translation," *Proc. EMNLP*, 2014, ss. 1724–1734.

[7] W. F. Holmgren, C. W. Hansen ve M. A. Mikofski, "pvlib python: A python package for modeling solar energy systems," *Journal of Open Source Software*, c. 3, sy. 29, s. 884, 2018.

[8] S. M. Lundberg ve S.-I. Lee, "A unified approach to interpreting model predictions," *Advances in Neural Information Processing Systems 30*, 2017, ss. 4765–4774.

[9] S. M. Lundberg vd., "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, c. 2, sy. 1, ss. 56–67, 2020.

[10] P. Zippenfenig, "Open-Meteo.com Weather API," Zenodo, 2023, doi: 10.5281/zenodo.7970649.

[11] H. Hersbach vd., "The ERA5 global reanalysis," *Quarterly Journal of the Royal Meteorological Society*, c. 146, sy. 730, ss. 1999–2049, 2020.

[12] J. W. Spencer, "Fourier series representation of the position of the sun," *Search*, c. 2, sy. 5, s. 172, 1971.

[13] J. E. Hay ve J. A. Davies, "Calculation of the solar radiation incident on an inclined surface," *Proc. First Canadian Solar Radiation Data Workshop*, 1980, ss. 59–72.

[14] D. Faiman, "Assessing the outdoor operating temperature of photovoltaic modules," *Progress in Photovoltaics: Research and Applications*, c. 16, sy. 4, ss. 307–315, 2008.

[15] A. P. Dobos, "PVWatts Version 5 Manual," National Renewable Energy Laboratory, Golden, CO, ABD, Tech. Rep. NREL/TP-6A20-62641, 2014.

[16] S. Seabold ve J. Perktold, "statsmodels: Econometric and statistical modeling with python," *Proc. 9th Python in Science Conf.*, 2010, ss. 92–96.
