# 🫁 Akciğer Hastalıkları Teşhis Modeli (Chest X-Ray, 14 Patoloji)

Göğüs röntgenlerinden **14 akciğer patolojisini aynı anda** tahmin eden çok etiketli (multi-label) bir derin öğrenme modeli. Eğitim kodu, değerlendirme sonuçları ve Gradio demo uygulaması bu repodadır. Model, web uygulaması **[CheXAssist](https://github.com/ozdizlekli/KlinikDestekveTriageSistemi)** içinde tarayıcıda (TensorFlow.js) çalışır.

> ⚠️ Bu proje bir **araştırma / eğitim prototipidir**, tanı koymaz ve klinik olarak doğrulanmamıştır.

## Özet

| | |
|---|---|
| **Görev** | 14 etiketli çok etiketli sınıflandırma (her etiket için bağımsız `sigmoid`) |
| **Veri** | NIH ChestX-ray14, 112.120 görüntünün **54.999**'u kullanıldı |
| **Model** | ImageNet ağırlıklı DenseNet121 (dondurulmuş) + `GlobalAveragePooling2D` + `Dropout(0.2)` + `Dense(14)` |
| **Eğitilen parametre** | 14.350 (toplam 7.051.854) |
| **Test AUC** | **0.8135** (doğrulama AUC 0.8101, 20. epoch) |

## Veri ve Bölünme

- Kaynak: [NIH Chest X-rays (Kaggle)](https://www.kaggle.com/datasets/nih-chest-xrays/data). Veri boyutu nedeniyle repoda yoktur.
- Etiket tablosu (`Data_Entry_2017.csv`) tüm 112.120 kayıt için bölündü, ardından yalnızca diskte bulunan görüntü paketleri kullanıldı. Sonuç: **43.881 eğitim / 5.579 doğrulama / 5.539 test** (toplam 54.999).
- Bölme `train_test_split(random_state=42)` ile **rastgele ve görüntü bazlıdır**.

Etiketler `np.unique` ile üretildiği için model çıktılarının sırası **alfabetiktir**:

`Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural_Thickening, Pneumonia, Pneumothorax`

Modeli başka bir yerde kullanırken etiketleri bu sırayla eşleştirin.

## Eğitim

| Ayar | Değer |
|---|---|
| Girdi | 224×224×3, `/255` |
| Omurga | DenseNet121 (ImageNet), **dondurulmuş** |
| Optimizer / lr | Adam, `1e-4` |
| Kayıp | `binary_crossentropy` |
| Batch / epoch | 32 / 20 |
| Veri artırma | döndürme ±20°, kaydırma 0.1, shear 0.1, zoom 0.1, yatay çevirme |
| Donanım | Apple Silicon (Metal) |

## Sonuçlar

![Eğitim grafiği](training_plot.png)

| Metrik | Değer |
|---|---|
| Doğrulama AUC (20. epoch) | 0.8101 |
| **Test AUC** | **0.8135** |
| Test kaybı | 0.1618 |

Kaynak: [`Proje_Raporu.pdf`](Proje_Raporu.pdf) ve `training_plot.png` (20 epoch'luk eğitim).

**Nasıl okunmalı?**

- Raporlanan AUC, Keras `AUC(name='auc')` ile hesaplanmıştır. `multi_label=True` verilmediği için **14 etiket tek havuzda** birleştirilir. Bu, patoloji bazlı AUC'lerin ortalaması değildir ve literatürdeki ChestX-ray14 sonuçlarıyla doğrudan karşılaştırılamaz.
- Binary accuracy (~%95) bilinçli olarak öne çıkarılmadı. Etiketler çok dengesiz olduğu için her şeye “yok” diyen bir model de yüksek doğruluk alır.
- `teshis.ipynb` içinde kayıtlı çıktı (Test AUC 0.7899, loss 0.1678) **yarıda kesilmiş (KeyboardInterrupt, 3. epoch) bir çalıştırmaya** aittir. Nihai sonuç yukarıdaki 20 epoch'luk eğitimdir.

## Sınırlamalar

- **Veri sızıntısı riski:** Bölme hasta bazlı (Patient ID) değil görüntü bazlıdır. NIH'te aynı hastanın birden çok röntgeni bulunur, bu yüzden aynı hasta hem eğitimde hem testte olabilir ve test AUC'si iyimser olabilir.
- **Alt küme:** Verinin yaklaşık yarısı kullanıldı. Model dosyasının adındaki `7packs`, ekranda doğrulanan 54.999 görüntü ile uyuşmaz, kullanılan paket sayısı net değildir.
- **Dengesizlik:** Sınıf ağırlığı / focal loss uygulanmadı. Rapora göre *Hernia* ve *Fibrosis* gibi nadir sınıflarda duyarlılık düşüktür.
- **Patoloji bazlı AUC, ROC eğrileri ve harici doğrulama yoktur.**
- Notebook'taki `pygad` ile hiper-parametre arama hücresi hata verip yarım kalmıştır (`train_datagen` tanımsız), bu çalışmanın sonucu yoktur.
- Rapor ikinci aşama (ince ayar) anlatır, ancak bunun kodu bu notebook'ta yoktur.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `teshis.ipynb` | Veri hazırlama, eğitim, değerlendirme, Grad-CAM fonksiyonu, model dışa aktarma |
| `app.py` | Gradio demo (`akciger_modeli_v2_7packs.keras` dosyasını yükler) |
| `Proje_Raporu.pdf` | Teknik rapor |
| `training_plot.png` | Eğitim / doğrulama AUC ve kayıp grafiği |
| `public/tfjs_model/` | TensorFlow.js'e dönüştürülmüş model |

## Çalıştırma

```bash
git clone https://github.com/ozdizlekli/akcigerteshis.git
cd akcigerteshis
pip install -r requirements.txt
python app.py        # model dosyası (.keras) aynı klasörde olmalıdır
```

Eğitilmiş `.keras` dosyası repoda yoktur. Yeniden üretmek için `teshis.ipynb` dosyasını NIH veri setiyle çalıştırın.

## İlgili proje

- 🩺 **Web uygulaması:** [CheXAssist](https://github.com/ozdizlekli/KlinikDestekveTriageSistemi)
