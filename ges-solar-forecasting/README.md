# GES Kısa Dönemli (Saatlik) Enerji Üretim Tahmini

Güneş enerjisi santralleri için saatlik AC üretimini 1 saat önceden tahmin eden, uçtan uca ve
veritabanı tabanlı bir sistem. Zeki Sistemlere Giriş dersi dönem projesi (#14).

- **Veri:** Open-Meteo Historical Weather API (ERA5). Konya Karapınar YEKA GES için 2024–2025 saatlik meteoroloji
  verisi kullanılır; üretim, pvlib ile doğrulanmış fiziksel bir PV modeliyle hesaplanır.
- **Veritabanı:** PostgreSQL 16 + TimescaleDB (hypertable, `time_bucket`). Modelleme ve arayüz veriyi yalnızca
  SQL ile okur.
- **Modeller:** SARIMAX, XGBoost (TimeSeriesSplit + RandomizedSearchCV + SHAP), LSTM ve GRU (PyTorch).
- **Arayüz:** Streamlit + Plotly, 5 sekme: veritabanı gezgini, model karşılaştırma, canlı tahmin, SHAP, dışa aktarım.

```text
Open-Meteo API ──► ETL + PV fiziksel modeli ──► PostgreSQL / TimescaleDB ──► Öznitelikler ──► 4 model
                                                        ▲                                       │
                     Streamlit arayüzü ◄────────────────┴──── tahminler, metrikler, SHAP ◄──────┘
```

## Test seti sonuçları (Karapınar, 13.09.2025 – 01.01.2026)

| Model | RMSE (MW) | MAE (MW) | R² | Gündüz RMSE (MW) | Skill (24 saat persistence) |
|---|---|---|---|---|---|
| **GRU** | **19,84** | **9,10** | **0,997** | **30,90** | **0,853** |
| LSTM | 20,89 | 9,73 | 0,997 | 32,00 | 0,845 |
| XGBoost | 23,27 | 10,55 | 0,996 | 36,84 | 0,828 |
| SARIMAX | 31,17 | 14,91 | 0,992 | 48,70 | 0,769 |
| Persistence-24 saat | 135,11 | 52,64 | 0,855 | 212,39 | 0 |

> Üretim verisi modellerin kullandığı hava verisinden simüle edildiği için bu hatalar iyimserdir; gerçek santral
> verisinde hataların daha yüksek olması beklenir. Ayrıntılı tartışma `docs/academic_report_draft.md` içindedir.

---

## Kurulum

### 1. Gereksinimler

- Python 3.10 – 3.13
- PostgreSQL 16 (önerilen: Docker ile TimescaleDB). Alternatif olarak yerel bir PostgreSQL kurulumu da yeterlidir.

### 2. Python ortamı

```bash
cd ges-solar-forecasting
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

Bağlantı bilgileri `.env` dosyasındadır. Varsayılanlar: `localhost:5432`, kullanıcı `ges_user`, parola
`ges_password`, veritabanı `ges_db`.

### 3a. Veritabanı: Docker ile TimescaleDB (önerilen)

```bash
docker compose up -d
```

Bu komut `timescale/timescaledb:2.32.2-pg16` imajını başlatır ve ilk açılışta `sql/schema.sql` dosyasını
otomatik uygular. İsteğe bağlı web tabanlı veritabanı arayüzü için `docker compose --profile tools up -d`
kullanın (Adminer: http://localhost:8080).

### 3b. Veritabanı: Yerel PostgreSQL (Docker olmadan)

macOS'te Homebrew ile kurup kullanıcıyı ve veritabanını oluşturun:

```bash
brew install postgresql@16
brew services start postgresql@16
export PATH="$(brew --prefix)/opt/postgresql@16/bin:$PATH"   # paket keg-only olduğu için psql PATH'te değildir
psql postgres -c "CREATE ROLE ges_user LOGIN PASSWORD 'ges_password';"
psql postgres -c "CREATE DATABASE ges_db OWNER ges_user;"
```

Homebrew kurulumunda yönetici rolü macOS kullanıcı adınızdır, `postgres` rolü yoktur; bu yüzden komutlar `-U`
olmadan çalıştırılır. Linux veya Windows kurulumlarında aynı iki komutu `psql -U postgres -c "..."` biçiminde
çalıştırın.

TimescaleDB eklentisi yoksa şema otomatik olarak düz PostgreSQL tablolarıyla kurulur. Bu durumda zaman
kümeleme `date_trunc` ile yapılır ve tüm özellikler çalışmaya devam eder.

### 4. Şemayı uygula ve hazır veritabanı yedeğini yükle (eğitim gerekmez)

Proje, raporda ve sunumda kullanılan eğitilmiş modellerle (`artifacts/`) ve bunlara ait veritabanı yedeğiyle
(`data/ges_db_snapshot.sql.gz`) birlikte gelir. Yedekte 4 santralin 2024–2025 saatlik hava ve üretim verisi ile
her santral için 4 modelin (toplam 16 koşu) eğitim kayıtları, tahminleri, metrikleri ve öznitelik önemleri bulunur.
Raporda ve sunumda kullanılan Konya Karapınar sonuçları bu koşuların arasındadır (run_id 9, 10, 13, 14).

```bash
python -m src.db.database --wait 60 --init --status
gunzip -c data/ges_db_snapshot.sql.gz | psql -1 -v ON_ERROR_STOP=1 -q -o /dev/null -h localhost -U ges_user -d ges_db
```

Yedek yüklenmeden önce tablolar boşaltılır; komut tekrar çalıştırılabilir. Docker kullanıyorsanız ikinci komut
`gunzip -c data/ges_db_snapshot.sql.gz | docker compose exec -T timescaledb psql -1 -v ON_ERROR_STOP=1 -q -o /dev/null -U ges_user -d ges_db`
biçimindedir. Yükleme bittikten sonra doğrudan 7. adıma geçin; 5. ve 6. adımlar yalnızca veriyi ve modelleri
sıfırdan üretmek içindir.

## Çalıştırma

### 5. (Opsiyonel) ETL: meteoroloji verisini çek, üretimi hesapla, veritabanına yaz (~10 sn)

Önce santralleri ekleyin, ardından veriyi çekin:

```bash
python -m src.db.database --seed-plants
python -m src.etl.fetch_and_load --plant karapinar --start 2024-01-01 --end 2025-12-31
```

Komut sonunda bir veri kalitesi raporu yazdırılır: satır sayısı, eksik değer, gece üretiminin 0 olması ve
performans oranı kontrolleri. Diğer lokasyonlar için `--plant ankara_polatli | antalya | sanliurfa`, hepsi için
`--all-plants` kullanın. Kaggle "Solar Power Generation Data" CSV'lerini aktarmak isterseniz (opsiyonel):
`python -m src.etl.fetch_and_load --kaggle-dir data/raw/kaggle --kaggle-plant 1`.

### 6. (Opsiyonel) Model eğitimi: 4 model, tahminler ve metrikler veritabanına (~8 dk)

```bash
python -m src.models.train_all --plant karapinar
```

Eğitilen modeller, ölçekleyiciler, SHAP değerleri ve grafikler `artifacts/` klasörüne, mevcut dosyaların
üzerine kaydedilir. Sonunda
test seti karşılaştırma tablosu yazdırılır. Hızlı bir deneme için `--quick`, yalnızca bazı modeller için
`--models xgboost gru` kullanın.

### 7. Arayüz

```bash
python -m streamlit run app/streamlit_app.py
```

Tarayıcıda http://localhost:8501 adresini açın.

**Bulutta yayın (kurulumsuz link):** Uygulama Streamlit Community Cloud + Neon (bulut PostgreSQL) üzerinde
yayınlanabilir. Adımlar `docs/DEPLOY_GUIDE.md` içindedir. Bağlantı tek satırlık `DATABASE_URL` ile (ortam
değişkeni veya Streamlit `st.secrets`) verilir; verilmezse yukarıdaki yerel ayarlar kullanılır.

### 8. Proje özeti notebook'u (opsiyonel)

```bash
python -m jupyter notebook notebooks/ges_proje_ozeti.ipynb
```

Veri özeti, model karşılaştırması, SHAP ve canlı tahmin adımlarını hücre hücre gösterir. Notebook
çıktılarıyla kaydedilmiştir; yeniden çalıştırmak için 4. adımın (veya 5–6. adımların) tamamlanmış olması gerekir.

## Klasör yapısı

```text
ges-solar-forecasting/
├── docker-compose.yml          TimescaleDB (+ opsiyonel Adminer)
├── requirements.txt / .env.example
├── sql/
│   ├── schema.sql              8 tablo, 3 hypertable, 2 görünüm
│   └── sample_queries.sql      Raporda kullanılabilecek 12 açıklamalı sorgu
├── src/
│   ├── config.py               Ayarlar ve santral kataloğu
│   ├── db/database.py          Bağlantı ve CRUD yardımcıları (SQLAlchemy + psycopg2)
│   ├── etl/fetch_and_load.py   Open-Meteo + PV fiziksel modeli + Kaggle yükleyici
│   ├── features/engineering.py Öznitelikler ve kronolojik %70/%15/%15 bölme
│   └── models/                 metrics, arima_model, xgboost_model, rnn_models, inference, train_all
├── app/streamlit_app.py        5 sekmeli arayüz
├── app/requirements.txt        Streamlit Community Cloud paket listesi (CPU-only, sade)
├── notebooks/ges_proje_ozeti.ipynb  Hücre hücre proje özeti
├── data/ges_db_snapshot.sql.gz Hazır veritabanı yedeği (veri + eğitim sonuçları)
├── docs/
│   ├── er_diagram.md           Mermaid ER diyagramı
│   ├── DEPLOY_GUIDE.md         Bulutta canlı yayın: Neon + Streamlit Community Cloud
│   └── academic_report_draft.md
└── artifacts/                  Eğitilmiş modeller, SHAP, grafikler, raporlar (depoda; train_all yeniden üretir)
```

## Sorun giderme

- **Bağlantı hatası:** Veritabanının çalıştığını ve `.env` içindeki port, kullanıcı ve parolanın doğru olduğunu
  kontrol edin. 5432 portu doluysa `.env` içinde `POSTGRES_PORT` değerini değiştirin (Docker da aynı değeri kullanır).
- **macOS'te segmentation fault:** PyTorch, XGBoost'tan önce yüklenirse OpenMP çakışması oluşur. Proje kodu bunu
  `src/__init__.py` içinde önler; kendi betiklerinizde torch'tan önce `import src` yapın.
- **Docker birimi doluyken şema değişikliği:** `python -m src.db.database --init` şemayı yeniden uygular.
  Tüm verileri silmek için `docker compose down -v` kullanın.
