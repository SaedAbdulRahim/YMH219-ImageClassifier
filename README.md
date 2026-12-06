# 🖼️ YMH219 - ML.NET ile Görüntü Sınıflandırma Uygulaması

![C#](https://img.shields.io/badge/C%23-239120?style=for-the-badge&logo=csharp&logoColor=white)
![.NET](https://img.shields.io/badge/.NET%2010.0-512BD4?style=for-the-badge&logo=dotnet&logoColor=white)
![Windows Forms](https://img.shields.io/badge/Windows%20Forms-0078D6?style=for-the-badge&logo=windows&logoColor=white)
![ML.NET](https://img.shields.io/badge/ML.NET-5.0-00A4EF?style=for-the-badge&logo=dotnet&logoColor=white)

**Nesne Tabanlı Programlama (YMH 219)** dersi kapsamında geliştirilmiş; **ML.NET** kullanarak seçilen bir görüntünün veya bir klasördeki tüm görüntülerin hangi kategoriye (**Araba**, **Çiçek**, **Kedi**, **Köpek**) ait olduğunu tahmin eden, tüm sınıfların olasılık (güven) skorlarını görsel çubuklarla listeleyen ve tahmin sonuçlarını `.txt` / `.csv` dosyasına dışa aktarabilen C# Windows Forms masaüstü uygulamasıdır.

---

## 🛠️ Kullanılan Teknolojiler ve NuGet Paketleri

| Kategori | Teknoloji / NuGet Paketi |
| :--- | :--- |
| **Programlama Dili** | C# |
| **Platform & Çerçeve** | .NET 10.0 (`net10.0-windows` - Windows Forms) |
| **Makine Öğrenmesi Çekirdeği (NuGet)** | `Microsoft.ML` (`5.0.0`) |
| **Görüntü İşleme & Piksel Çıkarımı (NuGet)** | `Microsoft.ML.ImageAnalytics` (`5.0.0`) (`LoadImages`, `ResizeImages`, `ExtractPixels`) |
| **Derin Özellik Çıkarımı / Transfer Öğrenme (NuGet)** | `Microsoft.ML.OnnxTransformer` (`5.0.0`) & `Microsoft.ML.OnnxRuntime` (`1.23.2`) |
| **Sınıflandırma Mimarisi** | `SqueezeNet 1.1` (Önceden Eğitilmiş CNN Özellik Çıkarıcı) + `LbfgsMaximumEntropy` (Çok Sınıflı Softmax) |

---

## 📊 Veri Seti ve Eğitim Ortamı Bilgileri

| Özellik | Detay |
| :--- | :--- |
| **Kategori Sayısı** | **4 Kategori:** `Araba`, `Çiçek`, `Kedi`, `Köpek` |
| **Eğitim Veri Seti (`Dataset/`)** | Toplam **40 etiketli görüntü** (her kategoride 10 adet gerçek renkli fotoğraf, `256×256 px` JPEG) |
| **Bağımsız Test Kümesi (`Assets/Samples/`)** | Eğitimde yer almayan **8 adet** test fotoğrafı (`320×320 px`, kategori başına 2 örnek) |
| **Veri Seti Kaynağı** | Wikimedia Commons açık lisanslı gerçek dünya fotoğrafları |
| **Eğitim Ortamı (CPU / GPU)** | **CPU:** Intel(R) Core(TM) i7-1065G7 @ 1.30GHz (4 Çekirdek) — *Taşınabilirlik amacıyla eğitim ve çıkarım CPU üzerinde çalıştırılmıştır* (Sistem GPU: NVIDIA GeForce GTX 1050 Max-Q) |
| **Doğruluk Metrikleri** | 5-Katlı Çapraz Doğrulama Macro Accuracy: **%95,0** · Bağımsız Test Kümesi Başarısı: **%100 (8/8)** |
| **Eğitim Süresi & Model Boyutu** | **~6,7 sn** (CPU) · `image_classifier_model.zip` (**4,38 MB**) |

---

## 🧱 Nesne Tabanlı Sınıf Tasarımı

| Sınıf / Arayüz | Sorumluluk |
| :--- | :--- |
| `IImageClassifierService` | Görüntü sınıflandırma motoru için bağımlılıkları soyutlayan ve `IDisposable` yaşam döngüsünü tanımlayan arayüz. |
| `MlNetImageClassifierService` | `Dataset/` altındaki klasörlerden ML.NET transfer öğrenme hattını kurar, 5-katlı çapraz doğrulama yapar, `.zip` modelini kaydedip yükler ve `PredictionEngine` ile tekli/toplu tahmin üretir. |
| `ImageInputData` & `ImagePredictionOutput` | ML.NET veri hattının (`IDataView`) giriş (`ImagePath`, `Label`) ve çıkış (`PredictedLabel`, `Score[]`) şema sınıfları. |
| `PredictionResult` & `ClassConfidenceScore` | Tahmin edilen etiketi, çıkarım süresini (`ms`), zaman damgasını ve tüm sınıfların yüzdesel olasılık dağılımını kapsüller. |
| `CategorySampleSummary` & `ModelTrainingSummary` | Veri setindeki kategori dağılımını ve model eğitimi sonrasında elde edilen doğruluk/süre metriklerini taşır. |
| `PredictionReportExporter` | Tekli veya toplu tahmin geçmişini Türkçe karakter uyumlu (UTF-8 BOM) `.txt` özet raporu veya `.csv` tablosu olarak diske yazar. |
| `MainForm` | `PictureBox` görüntü önizlemesini, tüm sınıfların olasılık çubuklarını, toplu tahmin `DataGridView` tablosunu ve hata/durum bildirim bandını yönetir. |

---

## ✨ Uygulamanın Temel Özellikleri ve Ek Geliştirmeler

- **4 Kategorili ML.NET Modeli (3+ Kategori Geliştirmesi):** `Araba`, `Çiçek`, `Kedi` ve `Köpek` sınıfları üzerinde eğitilmiş hazır `image_classifier_model.zip` modeli ile uygulama açılır açılmaz anında tahmin yapar; istenirse **Modeli Eğit** butonuyla `Dataset/` üzerinden canlı olarak yeniden eğitilebilir.
- **Görüntü Seçimi ve `PictureBox` Önizleme:** **Görüntü Seç** (`OpenFileDialog`) veya üst bardaki **Hazır Örnek** açılır menüsüyle seçilen fotoğraf dosya kilidi oluşturmadan `PictureBox` (`Zoom` modu) üzerinde görüntülenir.
- **Tüm Sınıfların Güven Skorlarını Listeleme:** Yalnızca en yüksek olasılıklı etiket değil, modeldeki **tüm sınıfların olasılık yüzdeleri (`%`)** büyükten küçüğe sıralı ve görsel ilerleme çubuklarıyla listelenir.
- **Klasördeki Tüm Görüntüleri Toplu Tahmin Etme:** **Klasör Tahmin Et** veya **Örnek Klasörü Test Et** butonlarıyla seçilen klasördeki tüm fotoğraflar arka planda (`async/await`) toplu olarak sınıflandırılır; tablodaki herhangi bir satıra tıklandığında ilgili görüntünün önizlemesi ve tüm sınıf dağılımı anında gösterilir.
- **Tahmin Sonuçlarını Dosyaya Kaydetme:** **Sonuçları Kaydet** (`SaveFileDialog`) ile tekli veya toplu tahmin sonuçları kategori bazlı özet içeren **`.txt`** raporu ya da Excel uyumlu **`.csv`** dosyası olarak diske kaydedilir.
- **Kapsamlı Hata Yönetimi:** Bulunamayan dosya, bozuk/0 baytlık görüntü, desteklenmeyen dosya uzantısı veya eksik/bozuk `.zip` model dosyası durumlarında uygulama çökmeden üst bildirim bandında anlaşılır Türkçe hata mesajı gösterir.

---

## 🚀 Kurulum ve Çalıştırma Adımları

1. Depoyu bilgisayarınıza klonlayın:
   ```bash
   git clone https://github.com/SaedAbdulRahim/YMH219-ImageClassifier.git
   cd YMH219-ImageClassifier
   ```
2. **`ImageClassifier.slnx`** dosyasını **Visual Studio 2022 / 2026** ile açıp **`F5`** tuşuna basın **veya** terminal üzerinden doğrudan çalıştırın:
   ```bash
   dotnet run --project src/ImageClassifier/ImageClassifier.csproj
   ```
3. Uygulama açıldığında hazır eğitilmiş model (`Assets/Model/image_classifier_model.zip`) otomatik olarak yüklenir:
   - **Görüntü Seç** butonuyla bilgisayarınızdaki bir fotoğrafı seçebilir veya **Hazır Örnek** açılır listesinden test görüntülerini deneyebilirsiniz.
   - **Klasör Tahmin Et** (veya **Örnek Klasörü Test Et**) ile bir klasördeki tüm resimleri tek seferde sınıflandırabilirsiniz.
   - **Sonuçları Kaydet** butonuyla tahmin tablosunu `.txt` veya `.csv` olarak kaydedebilirsiniz.

---

## 📸 Ekran Görüntüleri

### 1. Tekli Görüntü Tahmini, PictureBox Önizleme ve Tüm Sınıfların Güven Skorları
![Tekli Görüntü Tahmini ve Güven Skorları](screenshots/01-tekli-goruntu-tahmini-ve-guven-skorlari.png)

### 2. Klasördeki Tüm Görüntüleri Toplu Tahmin Etme ve Sonuçları Dosyaya Kaydetme
![Klasör Toplu Tahmin ve Rapor Kaydetme](screenshots/02-klasor-toplu-tahmin-ve-rapor-kaydetme.png)

### 3. Geçersiz / Bozuk Dosya ve Model Hata Yönetimi
![Hata Yönetimi](screenshots/03-hata-yonetimi-ve-gecersiz-dosya-kontrolu.png)

---

## ⚠️ Bilinen Sınırlamalar ve Geliştirme Notları

- **Veri Seti Kapsamı:** Model `Araba`, `Çiçek`, `Kedi` ve `Köpek` olmak üzere 4 temel kategoriyle eğitilmiştir. Bu dört sınıf dışındaki bir nesne verildiğinde Softmax katmanı görüntüyü görsel özellik bakımından en yakın mevcut sınıfa atar; `Dataset/` altına yeni bir klasör ve örnek resimler eklenip **Modeli Eğit** butonuna basılarak sınıf sayısı kod değişikliği olmadan artırılabilir.
- **Görüntü Ön İşleme:** Görüntüler çıkarım öncesinde `224×224` piksel boyutuna orantılı kırpılarak (`IsoCrop`) normalize edilir; aşırı düşük çözünürlüklü veya yoğun bulanıklık içeren görsellerde güven skoru düşebilir.
- **Tam Taşınabilirlik:** Kaydedilen `image_classifier_model.zip` dosyası hem ONNX özellik çıkarıcı katmanını hem de `LbfgsMaximumEntropy` sınıflandırıcı ağırlıklarını tek pakette barındırdığından ek kurulum veya internet bağlantısı gerektirmeden farklı bilgisayarlarda doğrudan çalışır.

---

## 👤 Öğrenci Bilgileri

- **Ad Soyad:** Saed Abdul Rahim
- **Öğrenci Numarası:** 260541332
