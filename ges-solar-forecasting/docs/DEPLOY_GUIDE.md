# Bulutta Canlı Yayın Kılavuzu (Streamlit Community Cloud + Neon)

Bu kılavuz, uygulamayı hocanın bilgisayarında hiçbir kurulum gerektirmeden bir web linkiyle açılır hale getirir.

- **Neon:** Ücretsiz bulut PostgreSQL. Veritabanı burada durur.
- **Streamlit Community Cloud:** Ücretsiz uygulama sunucusu. Arayüz kodu GitHub'dan buraya kurulur.

Toplam süre yaklaşık 20 dakikadır. Tüm adımlar ücretsiz hesaplarla yapılır.

> **Önemli:** Veritabanı adresi (`DATABASE_URL`) içinde parola vardır. Bu adresi GitHub'a, bir dosyaya veya
> sunuma koymayın. Adres yalnızca 2. adımdaki komutta ve 4. adımdaki Streamlit "Secrets" kutusunda kullanılır.

---

## 1) Neon'da ücretsiz veritabanı açın ve `DATABASE_URL`'i alın

1. https://neon.tech adresinde ücretsiz hesap açın (GitHub ile giriş yapabilirsiniz).
2. **New Project** ile yeni bir proje oluşturun:
   - **Name:** `ges`
   - **Postgres version:** önerilen (varsayılan) sürüm. 16 veya üzeri olmalı.
   - **Region:** **AWS US East (N. Virginia)**. Streamlit uygulamaları ABD'de çalıştığı için
     veritabanının da ABD'de olması uygulamayı hızlandırır.
3. Proje panelinde **Connect** düğmesine basın:
   - **Connection pooling** anahtarını **kapatın**. Bu, doğrudan bağlantı adresini verir.
   - Görünen bağlantı adresini kopyalayın. Adres şuna benzer:

     ```text
     postgresql://neondb_owner:PAROLA@ep-xxxx-xxxx.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require
     ```

Bu adres sizin `DATABASE_URL` değerinizdir.

## 2) Kendi bilgisayarınızdan tek komutla şemayı ve veriyi Neon'a yükleyin

Proje klasöründe sanal ortamı açın ve aşağıdaki komutu çalıştırın:

- Tırnakların arasına kendi adresinizi yapıştırın.
- Tek tırnaklar (`'...'`) gereklidir, çünkü adresteki `?` ve `&` karakterleri tırnaksız çalışmaz.

```bash
cd ~/Desktop/zeki-sistemler-odev/ges-solar-forecasting
```

```bash
source .venv/bin/activate
```

```bash
DATABASE_URL='postgresql://...buraya-kendi-adresiniz...' python -m src.db.database --init --restore data/ges_db_snapshot.sql.gz --status
```

Bu komut sırasıyla şunları yapar:

1. **Şemayı kurar:** 8 tablo, indeksler ve görünümler oluşturulur. Neon TimescaleDB eklentisini sunduğu için
   zaman serisi tabloları otomatik olarak hypertable'a çevrilir.
2. **Hazır yedeği yükler:** `data/ges_db_snapshot.sql.gz`. Bu yedek, ETL'in (Open-Meteo verisi ve üretim
   hesabı) ve `train_all` eğitiminin ürettiği verinin ve sonuçların tamamını içerir. Eğitim tekrarlanmaz.
   Böylece sunumdaki sayılar, Neon'daki sonuçlar ve GitHub'a gidecek modeller birbiriyle aynı kalır.
3. **Durumu gösterir.** Beklenen çıktı aşağıdadır. İlk satırda "düz PostgreSQL modu" da yazabilir; iki durumda
   da uygulama aynı şekilde çalışır.

```text
[OK] Şema uygulandı (TimescaleDB modu).
[OK] Yedek yüklendi: 224,780 satır, 8 tablo.
          table_name  row_count ...
              plants          4
weather_measurements      70176
    power_generation      70176
          model_runs         16
   model_predictions      83984
  evaluation_metrics         48
 feature_importances        376
     prediction_logs          0
```

Yükleme tek bir işlem (transaction) olarak yapılır: hata çıkarsa veritabanında hiçbir şey değişmez ve komutu
tekrar çalıştırabilirsiniz. Komut her çalıştığında veritabanını yedekteki hale geri getirir. Canlı demoda
eklenen tahmin kayıtları da bu sırada silinir.

## 3) Projeyi GitHub'a yükleyin

Proje, mevcut `zeki-sistemler-odev` deposunun `ges-solar-forecasting/` klasöründedir. Değişiklikleri
gönderin:

```bash
cd ~/Desktop/zeki-sistemler-odev
```

```bash
git add ges-solar-forecasting
```

```bash
git commit -m "Streamlit Cloud + Neon yayını için hazırlık"
```

```bash
git push
```

Bu gönderime şunlar dahildir:

- `artifacts/` klasörü (eğitilmiş modeller ve SHAP grafikleri, yaklaşık 2 MB). Bulut uygulaması modelleri
  buradan yükler.
- `app/requirements.txt`. Streamlit Cloud kurulacak paketleri bu dosyadan okur. Liste sadeleştirilmiştir:
  CUDA'sız, yalnızca CPU sürümleri.

`.env` ve `.streamlit/secrets.toml` dosyaları `.gitignore` sayesinde gönderilmez.

## 4) share.streamlit.io'da uygulamayı bağlayın ve `DATABASE_URL`'i Secrets'a yapıştırın

1. https://share.streamlit.io adresine GitHub hesabınızla girin.
2. **Create app** düğmesine basın ve **Deploy a public app from GitHub** seçeneğini seçin.
3. Formu şöyle doldurun:
   - **Repository:** `kullanıcı-adınız/zeki-sistemler-odev`
   - **Branch:** `main`
   - **Main file path:** `ges-solar-forecasting/app/streamlit_app.py`
   - **App URL:** isterseniz kısa bir ad verin, ör. `ges-uretim-tahmini`.
4. **Advanced settings** bölümünü açın:
   - **Python version:** `3.13` (bilgisayarınızdaki sürümle aynı).
   - **Secrets** kutusuna şu satırı yapıştırın. Adres çift tırnak içinde olmalıdır.

     ```toml
     DATABASE_URL = "postgresql://...buraya-kendi-adresiniz..."
     ```

5. **Save** ve ardından **Deploy** düğmesine basın.

İlk kurulum paketler indirildiği için 3–5 dakika sürer. Sonraki açılışlar hızlıdır.

## 5) Canlı linkte test edin

Açılan linkte (ör. `https://ges-uretim-tahmini.streamlit.app`) şunları kontrol edin:

1. **📊 Genel Bakış & Veritabanı:** Kırmızı "Veritabanına bağlanılamadı" kutusu çıkmamalı. Üstte PostgreSQL ve
   TimescaleDB sürümleri görünmeli. Tablolardaki satır sayıları 2. adımdaki çıktıyla aynı olmalı.
2. **🏁 Model Karşılaştırma:** GRU 19,84, LSTM 20,89, XGBoost 23,27, SARIMAX 31,17 MW (RMSE).
3. **⚡ Canlı Tahmin & Simülasyon:** Model GRU, tarih 31.12.2025, saat 13. "Tahmin et" ≈ 200,1 MW vermeli.
   GHI'yi 450 yapınca ≈ 472,9 MW çıkmalı ve yeşil "Tahmin kaydedildi" mesajı görünmeli.
4. **📊 Genel Bakış & Veritabanı → Salt-okunur SQL sorgusu çalıştır:** Aşağıdaki sorgu az önceki tahmini
   kayıt saatiyle göstermeli.

   ```sql
   SELECT log_id, to_char(requested_at AT TIME ZONE 'Europe/Istanbul', 'HH24:MI:SS') AS kayit_saati, target_ts, model_name, mode, round((predicted_power_kw / 1000)::numeric, 1) AS tahmin_mw, input_features->>'shortwave_radiation' AS ghi FROM prediction_logs ORDER BY log_id DESC LIMIT 5;
   ```

**Sunum günü:** Linki dersten 10 dakika önce bir kez açın.

- Streamlit uygulaması uzun süre ziyaret edilmezse uykuya geçer. Sayfada "Yes, get this app back up!"
  düğmesi görünürse basın; uygulama yaklaşık 1 dakikada açılır.
- Neon veritabanı da boştayken uyur, ancak ilk sorguda birkaç saniye içinde kendiliğinden uyanır.

---

## Sorun giderme

- **"Error installing requirements":** Advanced settings'te Python sürümünün 3.13 (veya 3.12 / 3.11) seçili
  olduğunu kontrol edin. Sürümü değiştirmek için uygulamayı silip aynı ayarlarla yeniden oluşturun.
- **Arayüzde bağlantı hatası:**
  - Secrets'taki adres çift tırnak içinde mi ve 2. adımda kullanılan adresle aynı mı?
  - Secrets'ı değiştirmek için uygulama menüsünden **Settings → Secrets**'a gidin. Kaydedince uygulama yeniden
    başlar.
- **2. adımda bağlantı hatası:** Adresin tek tırnak içinde olduğundan ve Neon'da "Connection pooling"
  kapalıyken kopyalandığından emin olun.
- **2. adımda TimescaleDB / hypertable ile ilgili bir hata:** Neon'da projeyi silip 1. adımla yeniden oluşturun.
  Ardından komutu başına `USE_TIMESCALEDB=0` ekleyerek tekrar çalıştırın. Bu durumda tablolar düz PostgreSQL
  tablosu olur; uygulama aynı şekilde çalışır.

  ```bash
  USE_TIMESCALEDB=0 DATABASE_URL='postgresql://...' python -m src.db.database --init --restore data/ges_db_snapshot.sql.gz --status
  ```
- **Kod değişikliği:** `git push` sonrasında uygulama kendini birkaç dakika içinde günceller.
