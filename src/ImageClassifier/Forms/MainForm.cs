using ImageClassifier.Models;
using ImageClassifier.Services;

namespace ImageClassifier.Forms;

/// <summary>
/// ML.NET görüntü sınıflandırma uygulamasının ana Windows Forms kullanıcı arayüzü.
/// Tekli görüntü tahmini, tüm sınıfların olasılık dağılımı, klasörden toplu tahmin,
/// sonuçları dosyaya (.txt / .csv) kaydetme ve model yeniden eğitme işlevlerini koordine eder.
/// </summary>
public class MainForm : Form
{
    private readonly IImageClassifierService _classifier;
    private readonly PredictionReportExporter _exporter = new();
    private readonly List<PredictionResult> _predictionHistory = new();

    private string[] _sampleFiles = Array.Empty<string>();
    private bool _suppressSampleComboEvent;
    private bool _suppressGridSelectionEvent;

    // Üst araç çubuğu kontrolleri
    private readonly Button _btnSelectImage;
    private readonly ComboBox _cmbQuickSamples;
    private readonly Button _btnBatchFolder;
    private readonly Button _btnExportResults;
    private readonly Button _btnTrainModel;
    private readonly Label _lblModelStatus;

    // Uyarı / bilgi bandı
    private readonly Panel _bannerPanel;
    private readonly Label _lblBannerText;

    // Sol panel: PictureBox ve ana tahmin kartı
    private readonly PictureBox _picPreview;
    private readonly Label _lblImageMeta;
    private readonly Panel _predictionHighlightPanel;
    private readonly Label _lblPredictedCategory;
    private readonly Label _lblConfidenceDetail;

    // Sağ panel: Tüm sınıfların güven skorları, toplu tahmin tablosu ve veri seti özeti
    private readonly Panel _scoresContainer;
    private readonly DataGridView _gridResults;
    private readonly Label _lblBatchSummary;
    private readonly Label _lblDatasetSummary;
    private readonly Label _lblModelPathInfo;
    private readonly Button _btnLoadCustomModel;

    public IImageClassifierService Classifier => _classifier;
    public IReadOnlyList<PredictionResult> PredictionHistory => _predictionHistory;

    public MainForm()
    {
        Text = "YMH219 - ML.NET ile Görüntü Sınıflandırma";
        ClientSize = new Size(1180, 700);
        MinimumSize = new Size(1060, 620);
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Color.FromArgb(241, 245, 249);
        Font = new Font("Segoe UI", 9.5f);

        string baseDir = AppContext.BaseDirectory;
        string datasetDir = Path.Combine(baseDir, "Dataset");
        string modelPath = Path.Combine(baseDir, "Assets", "Model", "image_classifier_model.zip");
        string backbonePath = Path.Combine(baseDir, "Assets", "Backbone", "squeezenet1.1-7.onnx");

        _classifier = new MlNetImageClassifierService(datasetDir, modelPath, backbonePath);

        // --- 1. Üst Kontrol Çubuğu ---
        var topBar = new Panel
        {
            Dock = DockStyle.Top,
            Height = 58,
            BackColor = Color.FromArgb(15, 23, 42),
            Padding = new Padding(12, 11, 14, 11)
        };

        var leftTools = new FlowLayoutPanel
        {
            Dock = DockStyle.Left,
            AutoSize = true,
            WrapContents = false,
            BackColor = Color.Transparent
        };

        _btnSelectImage = CreateToolbarButton("Görüntü Seç", new Size(116, 34), Color.FromArgb(37, 99, 235));
        _btnSelectImage.Click += BtnSelectImage_Click;

        var lblSample = new Label
        {
            Text = "Hazır Örnek:",
            ForeColor = Color.FromArgb(203, 213, 225),
            AutoSize = true,
            Margin = new Padding(6, 8, 4, 0)
        };

        _cmbQuickSamples = new ComboBox
        {
            DropDownStyle = ComboBoxStyle.DropDownList,
            Width = 170,
            Margin = new Padding(0, 5, 8, 0)
        };
        _cmbQuickSamples.SelectedIndexChanged += CmbQuickSamples_SelectedIndexChanged;

        _btnBatchFolder = CreateToolbarButton("Klasör Tahmin Et", new Size(138, 34), Color.FromArgb(124, 58, 237));
        _btnBatchFolder.Click += BtnBatchFolder_Click;

        _btnExportResults = CreateToolbarButton("Sonuçları Kaydet", new Size(136, 34), Color.FromArgb(13, 148, 136));
        _btnExportResults.Click += BtnExportResults_Click;

        _btnTrainModel = CreateToolbarButton("Modeli Eğit", new Size(108, 34), Color.FromArgb(22, 163, 74));
        _btnTrainModel.Click += BtnTrainModel_Click;

        leftTools.Controls.AddRange(new Control[]
        {
            _btnSelectImage, lblSample, _cmbQuickSamples, _btnBatchFolder, _btnExportResults, _btnTrainModel
        });

        _lblModelStatus = new Label
        {
            Text = "● Durum: Başlatılıyor...",
            ForeColor = Color.FromArgb(74, 222, 128),
            Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
            Dock = DockStyle.Right,
            AutoSize = true,
            TextAlign = ContentAlignment.MiddleRight
        };

        topBar.Controls.Add(_lblModelStatus);
        topBar.Controls.Add(leftTools);

        // --- 2. Hata ve Bilgi Bildirim Bandı ---
        _bannerPanel = new Panel
        {
            Dock = DockStyle.Top,
            Height = 38,
            BackColor = Color.FromArgb(254, 226, 226),
            Padding = new Padding(14, 6, 14, 6),
            Visible = false
        };

        var btnCloseBanner = new Button
        {
            Text = "✕",
            Dock = DockStyle.Right,
            Width = 30,
            FlatStyle = FlatStyle.Flat,
            ForeColor = Color.FromArgb(153, 27, 27),
            Cursor = Cursors.Hand
        };
        btnCloseBanner.FlatAppearance.BorderSize = 0;
        btnCloseBanner.Click += (_, _) => _bannerPanel.Visible = false;

        _lblBannerText = new Label
        {
            Dock = DockStyle.Fill,
            ForeColor = Color.FromArgb(153, 27, 27),
            Font = new Font("Segoe UI", 9f, FontStyle.Bold),
            TextAlign = ContentAlignment.MiddleLeft
        };

        _bannerPanel.Controls.Add(_lblBannerText);
        _bannerPanel.Controls.Add(btnCloseBanner);

        // --- 3. Alt Bilgi Çubuğu ---
        var footer = new Label
        {
            Dock = DockStyle.Bottom,
            Height = 28,
            BackColor = Color.FromArgb(226, 232, 240),
            ForeColor = Color.FromArgb(71, 85, 105),
            Font = new Font("Segoe UI", 8.5f, FontStyle.Italic),
            TextAlign = ContentAlignment.MiddleCenter,
            Text = "YMH219 Nesne Tabanlı Programlama — ML.NET Görüntü Sınıflandırma (SqueezeNet 1.1 ONNX Özellik Çıkarımı + L-BFGS Maximum Entropy)"
        };

        // --- 4. Ana İçerik Düzeni (Sol: Önizleme & Tahmin, Sağ: Olasılıklar & Toplu Sonuçlar) ---
        var mainGrid = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 2,
            RowCount = 1,
            Padding = new Padding(14, 12, 14, 10),
            BackColor = Color.FromArgb(241, 245, 249)
        };
        mainGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 47f));
        mainGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 53f));
        mainGrid.RowStyles.Add(new RowStyle(SizeType.Percent, 100f));

        // === SOL KART: PictureBox ve Seçili Görüntü Tahmin Sonucu ===
        var leftCard = CreateCardPanel(new Padding(14));
        leftCard.Margin = new Padding(0, 0, 8, 0);

        var leftLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 4
        };
        leftLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 26f));
        leftLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 22f));
        leftLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 100f));
        leftLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 96f));

        var lblPreviewHeader = new Label
        {
            Text = "Seçilen Görüntü Önizleme",
            Font = new Font("Segoe UI", 11f, FontStyle.Bold),
            ForeColor = Color.FromArgb(15, 23, 42),
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft
        };

        _lblImageMeta = new Label
        {
            Text = "Henüz bir görüntü seçilmedi.",
            Font = new Font("Segoe UI", 8.75f),
            ForeColor = Color.FromArgb(100, 116, 139),
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft
        };

        _picPreview = new PictureBox
        {
            Dock = DockStyle.Fill,
            BackColor = Color.FromArgb(15, 23, 42),
            SizeMode = PictureBoxSizeMode.Zoom,
            Margin = new Padding(0, 4, 0, 10)
        };

        _predictionHighlightPanel = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.FromArgb(238, 242, 255),
            Padding = new Padding(14, 10, 14, 10)
        };
        _predictionHighlightPanel.Paint += (_, e) =>
        {
            using var pen = new Pen(Color.FromArgb(165, 180, 252), 1);
            e.Graphics.DrawRectangle(pen, 0, 0, _predictionHighlightPanel.Width - 1, _predictionHighlightPanel.Height - 1);
        };

        _lblPredictedCategory = new Label
        {
            Text = "Tahmin Edilen Kategori: —",
            Font = new Font("Segoe UI", 14f, FontStyle.Bold),
            ForeColor = Color.FromArgb(30, 58, 138),
            Dock = DockStyle.Top,
            Height = 34,
            TextAlign = ContentAlignment.MiddleLeft
        };

        _lblConfidenceDetail = new Label
        {
            Text = "Bir görüntü seçerek veya hazır örneklerden birini yükleyerek sınıflandırma başlatın.",
            Font = new Font("Segoe UI", 9.5f, FontStyle.Regular),
            ForeColor = Color.FromArgb(51, 65, 85),
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft
        };

        _predictionHighlightPanel.Controls.Add(_lblConfidenceDetail);
        _predictionHighlightPanel.Controls.Add(_lblPredictedCategory);

        leftLayout.Controls.Add(lblPreviewHeader, 0, 0);
        leftLayout.Controls.Add(_lblImageMeta, 0, 1);
        leftLayout.Controls.Add(_picPreview, 0, 2);
        leftLayout.Controls.Add(_predictionHighlightPanel, 0, 3);
        leftCard.Controls.Add(leftLayout);

        // === SAĞ KART: Tüm Sınıf Skorları + Toplu Tahmin Tablosu + Veri Seti Özeti ===
        var rightCard = CreateCardPanel(new Padding(14));
        rightCard.Margin = new Padding(8, 0, 0, 0);

        var rightLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 6
        };
        rightLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 26f));
        rightLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 162f));
        rightLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 30f));
        rightLayout.RowStyles.Add(new RowStyle(SizeType.Percent, 100f));
        rightLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 26f));
        rightLayout.RowStyles.Add(new RowStyle(SizeType.Absolute, 84f));

        var lblScoresHeader = new Label
        {
            Text = "Tüm Sınıfların Güven Skorları (Olasılık Dağılımı)",
            Font = new Font("Segoe UI", 10.5f, FontStyle.Bold),
            ForeColor = Color.FromArgb(15, 23, 42),
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft
        };

        _scoresContainer = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.FromArgb(248, 250, 252),
            Padding = new Padding(10, 8, 10, 8),
            AutoScroll = true,
            Margin = new Padding(0, 2, 0, 8)
        };
        _scoresContainer.Paint += (_, e) =>
        {
            using var pen = new Pen(Color.FromArgb(226, 232, 240));
            e.Graphics.DrawRectangle(pen, 0, 0, _scoresContainer.Width - 1, _scoresContainer.Height - 1);
        };

        // Toplu tahmin başlığı ve hızlı örnek klasör butonu
        var batchHeaderPanel = new Panel { Dock = DockStyle.Fill };
        var lblBatchHeader = new Label
        {
            Text = "Tahmin Listesi ve Toplu Sonuçlar",
            Font = new Font("Segoe UI", 10.5f, FontStyle.Bold),
            ForeColor = Color.FromArgb(15, 23, 42),
            Dock = DockStyle.Left,
            AutoSize = true,
            Padding = new Padding(0, 4, 0, 0)
        };

        var btnQuickBatch = new Button
        {
            Text = "Örnek Klasörü Test Et",
            Dock = DockStyle.Right,
            Width = 180,
            FlatStyle = FlatStyle.Flat,
            BackColor = Color.FromArgb(243, 232, 255),
            ForeColor = Color.FromArgb(107, 33, 168),
            Font = new Font("Segoe UI", 8.25f, FontStyle.Bold),
            Cursor = Cursors.Hand
        };
        btnQuickBatch.FlatAppearance.BorderColor = Color.FromArgb(216, 180, 254);
        btnQuickBatch.Click += async (_, _) =>
        {
            string samplesFolder = Path.Combine(AppContext.BaseDirectory, "Assets", "Samples");
            await RunBatchOnFolderAsync(samplesFolder);
        };

        batchHeaderPanel.Controls.Add(btnQuickBatch);
        batchHeaderPanel.Controls.Add(lblBatchHeader);

        _gridResults = CreateResultsGrid();
        _gridResults.SelectionChanged += GridResults_SelectionChanged;

        _lblBatchSummary = new Label
        {
            Text = "Toplam Kayıt: 0 görüntü",
            Font = new Font("Segoe UI", 8.75f, FontStyle.Bold),
            ForeColor = Color.FromArgb(71, 85, 105),
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft
        };

        // Alt veri seti ve model yönetim kutusu
        var modelBox = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.FromArgb(248, 250, 252),
            Padding = new Padding(10, 8, 10, 8)
        };
        modelBox.Paint += (_, e) =>
        {
            using var pen = new Pen(Color.FromArgb(226, 232, 240));
            e.Graphics.DrawRectangle(pen, 0, 0, modelBox.Width - 1, modelBox.Height - 1);
        };

        _btnLoadCustomModel = new Button
        {
            Text = "Model Seç (.zip)",
            Dock = DockStyle.Right,
            Width = 132,
            FlatStyle = FlatStyle.Flat,
            BackColor = Color.FromArgb(51, 65, 85),
            ForeColor = Color.White,
            Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
            Cursor = Cursors.Hand
        };
        _btnLoadCustomModel.FlatAppearance.BorderSize = 0;
        _btnLoadCustomModel.Click += BtnLoadCustomModel_Click;

        var modelTextStack = new Panel { Dock = DockStyle.Fill, Padding = new Padding(0, 0, 8, 0) };
        _lblDatasetSummary = new Label
        {
            Text = "Veri Seti: Yükleniyor...",
            Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
            ForeColor = Color.FromArgb(15, 23, 42),
            Dock = DockStyle.Top,
            Height = 24,
            TextAlign = ContentAlignment.MiddleLeft
        };
        _lblModelPathInfo = new Label
        {
            Text = "Model: —",
            Font = new Font("Segoe UI", 8.5f),
            ForeColor = Color.FromArgb(100, 116, 139),
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleLeft
        };
        modelTextStack.Controls.Add(_lblModelPathInfo);
        modelTextStack.Controls.Add(_lblDatasetSummary);

        modelBox.Controls.Add(modelTextStack);
        modelBox.Controls.Add(_btnLoadCustomModel);

        rightLayout.Controls.Add(lblScoresHeader, 0, 0);
        rightLayout.Controls.Add(_scoresContainer, 0, 1);
        rightLayout.Controls.Add(batchHeaderPanel, 0, 2);
        rightLayout.Controls.Add(_gridResults, 0, 3);
        rightLayout.Controls.Add(_lblBatchSummary, 0, 4);
        rightLayout.Controls.Add(modelBox, 0, 5);
        rightCard.Controls.Add(rightLayout);

        mainGrid.Controls.Add(leftCard, 0, 0);
        mainGrid.Controls.Add(rightCard, 1, 0);

        Controls.Add(mainGrid);
        Controls.Add(footer);
        Controls.Add(_bannerPanel);
        Controls.Add(topBar);

        Shown += MainForm_Shown;
        FormClosed += (_, _) =>
        {
            _picPreview.Image?.Dispose();
            _classifier.Dispose();
        };
    }

    private async void MainForm_Shown(object? sender, EventArgs e)
    {
        RefreshDatasetSummaryLabels();
        PopulateSampleDropdown();

        try
        {
            if (File.Exists(_classifier.ModelFilePath))
            {
                _classifier.LoadModel();
                var categories = _classifier.GetDatasetSummary();
                UpdateModelStatusBadge($"● Model Hazır ({categories.Count} Kategori Yüklendi)", isReady: true);
            }
            else
            {
                SetControlsBusy(true, "● İlk açılış: ML.NET modeli eğitiliyor...");
                var summary = await Task.Run(() => _classifier.TrainAndSaveModel());
                SetControlsBusy(false, $"● Model Eğitildi ({summary.CategoryCount} Kategori · CV %{summary.MacroAccuracy * 100:F0})");
                RefreshDatasetSummaryLabels();
            }

            if (_sampleFiles.Length > 0)
            {
                _cmbQuickSamples.SelectedIndex = 1;
            }
        }
        catch (Exception ex)
        {
            SetControlsBusy(false, "● Model Hatası");
            ShowBanner($"Model başlatma hatası: {ex.Message}", isError: true);
        }
    }

    /// <summary>
    /// Verilen dosya yolundaki görüntüyü doğrular, PictureBox'ta gösterir ve ML.NET tahminini çalıştırır.
    /// </summary>
    public bool ClassifyImageFromPath(string imagePath, bool appendToHistory = true)
    {
        try
        {
            _bannerPanel.Visible = false;
            var result = _classifier.PredictSingleImage(imagePath);

            DisplayImageInPreview(imagePath);
            RenderPredictionDetails(result);
            SyncSampleDropdownSelection(imagePath);

            if (appendToHistory)
            {
                _predictionHistory.Insert(0, result);
                RefreshResultsGrid(selectRowIndex: 0);
            }

            return true;
        }
        catch (Exception ex)
        {
            ShowBanner($"Görüntü işleme hatası: {ex.Message}", isError: true);
            return false;
        }
    }

    /// <summary>
    /// Bir klasördeki tüm desteklenen görüntüleri arka planda toplu olarak tahmin eder ve tabloyu günceller.
    /// </summary>
    public async Task<int> RunBatchOnFolderAsync(string folderPath)
    {
        try
        {
            _bannerPanel.Visible = false;
            SetControlsBusy(true, "● Klasördeki görüntüler toplu tahmin ediliyor...");

            List<string> skipped = new();
            var progress = new Progress<(int current, int total, string fileName)>(p =>
            {
                _lblModelStatus.Text = $"● Tahmin Ediliyor ({p.current}/{p.total}): {p.fileName}";
            });

            var batchResults = await Task.Run(() => _classifier.PredictFolder(folderPath, out skipped, progress));

            _predictionHistory.Clear();
            _predictionHistory.AddRange(batchResults);
            RefreshResultsGrid(selectRowIndex: batchResults.Count > 0 ? 0 : -1);

            if (batchResults.Count > 0)
            {
                DisplayImageInPreview(batchResults[0].ImagePath);
                RenderPredictionDetails(batchResults[0]);
                SyncSampleDropdownSelection(batchResults[0].ImagePath);
            }

            var catCount = _classifier.GetDatasetSummary().Count;
            SetControlsBusy(false, $"● Model Hazır ({catCount} Kategori)");

            if (skipped.Count > 0)
            {
                ShowBanner(
                    $"Toplu tahmin tamamlandı ({batchResults.Count} başarılı, {skipped.Count} geçersiz dosya atlandı: {skipped[0]})",
                    isError: true);
            }
            else
            {
                ShowBanner(
                    $"Klasördeki {batchResults.Count} görüntü başarıyla sınıflandırıldı ({Path.GetFileName(folderPath)}).",
                    isError: false);
            }

            return batchResults.Count;
        }
        catch (Exception ex)
        {
            SetControlsBusy(false, _classifier.IsModelLoaded ? "● Model Hazır" : "● Model Yüklenmedi");
            ShowBanner($"Toplu tahmin hatası: {ex.Message}", isError: true);
            return 0;
        }
    }

    /// <summary>
    /// Mevcut tahmin listesini belirtilen dosya yoluna (.txt veya .csv) dışa aktarır.
    /// </summary>
    public bool ExportCurrentResultsToFile(string outputPath)
    {
        try
        {
            _exporter.Export(outputPath, _predictionHistory);
            ShowBanner(
                $"{_predictionHistory.Count} adet tahmin sonucu başarıyla kaydedildi: {Path.GetFileName(outputPath)}",
                isError: false);
            return true;
        }
        catch (Exception ex)
        {
            ShowBanner($"Dosya kaydetme hatası: {ex.Message}", isError: true);
            return false;
        }
    }

    public void ShowBanner(string message, bool isError)
    {
        _bannerPanel.BackColor = isError
            ? Color.FromArgb(254, 226, 226)
            : Color.FromArgb(220, 252, 231);

        _lblBannerText.ForeColor = isError
            ? Color.FromArgb(153, 27, 27)
            : Color.FromArgb(22, 101, 52);

        _lblBannerText.Text = (isError ? "⚠ " : "✓ ") + message;
        _bannerPanel.Visible = true;
    }

    private void BtnSelectImage_Click(object? sender, EventArgs e)
    {
        using var dialog = new OpenFileDialog
        {
            Title = "Sınıflandırılacak Görüntüyü Seçin",
            Filter = "Görüntü Dosyaları (*.jpg;*.jpeg;*.png;*.bmp)|*.jpg;*.jpeg;*.png;*.bmp|Tüm Dosyalar (*.*)|*.*",
            InitialDirectory = Directory.Exists(Path.Combine(AppContext.BaseDirectory, "Assets", "Samples"))
                ? Path.Combine(AppContext.BaseDirectory, "Assets", "Samples")
                : Environment.GetFolderPath(Environment.SpecialFolder.MyPictures)
        };

        if (dialog.ShowDialog(this) == DialogResult.OK)
        {
            _suppressSampleComboEvent = true;
            _cmbQuickSamples.SelectedIndex = 0;
            _suppressSampleComboEvent = false;

            ClassifyImageFromPath(dialog.FileName);
        }
    }

    private void CmbQuickSamples_SelectedIndexChanged(object? sender, EventArgs e)
    {
        if (_suppressSampleComboEvent || _cmbQuickSamples.SelectedIndex <= 0)
        {
            return;
        }

        int idx = _cmbQuickSamples.SelectedIndex - 1;
        if (idx >= 0 && idx < _sampleFiles.Length)
        {
            ClassifyImageFromPath(_sampleFiles[idx]);
        }
    }

    private async void BtnBatchFolder_Click(object? sender, EventArgs e)
    {
        string defaultSamples = Path.Combine(AppContext.BaseDirectory, "Assets", "Samples");
        using var dialog = new FolderBrowserDialog
        {
            Description = "Toplu sınıflandırılacak görüntülerin bulunduğu klasörü seçin",
            UseDescriptionForTitle = true,
            InitialDirectory = Directory.Exists(defaultSamples) ? defaultSamples : AppContext.BaseDirectory
        };

        if (dialog.ShowDialog(this) == DialogResult.OK)
        {
            await RunBatchOnFolderAsync(dialog.SelectedPath);
        }
    }

    private void BtnExportResults_Click(object? sender, EventArgs e)
    {
        if (_predictionHistory.Count == 0)
        {
            ShowBanner("Kaydedilecek tahmin sonucu bulunmuyor. Önce bir görüntü veya klasör tahmin edin.", isError: true);
            return;
        }

        using var dialog = new SaveFileDialog
        {
            Title = "Tahmin Sonuçlarını Dosyaya Kaydet",
            Filter = "Metin Raporu (*.txt)|*.txt|CSV Tablosu (*.csv)|*.csv",
            FileName = $"tahmin_sonuclari_{DateTime.Now:yyyyMMdd_HHmm}.txt"
        };

        if (dialog.ShowDialog(this) == DialogResult.OK)
        {
            ExportCurrentResultsToFile(dialog.FileName);
        }
    }

    private async void BtnTrainModel_Click(object? sender, EventArgs e)
    {
        try
        {
            _bannerPanel.Visible = false;
            SetControlsBusy(true, "● ML.NET Modeli Eğitiliyor...");

            var summary = await Task.Run(() => _classifier.TrainAndSaveModel());

            SetControlsBusy(false, $"● Model Hazır ({summary.CategoryCount} Kategori · CV %{summary.MacroAccuracy * 100:F1})");
            RefreshDatasetSummaryLabels();

            ShowBanner(
                $"Model {summary.TotalImageCount} görüntü ({summary.CategoryCount} kategori) ile {summary.TrainingDuration.TotalSeconds:F1} sn'de eğitildi. " +
                $"Çapraz Doğrulama Başarısı: %{summary.MacroAccuracy * 100:F1}",
                isError: false);
        }
        catch (Exception ex)
        {
            SetControlsBusy(false, _classifier.IsModelLoaded ? "● Model Hazır" : "● Model Hatası");
            ShowBanner($"Model eğitimi başarısız oldu: {ex.Message}", isError: true);
        }
    }

    private void BtnLoadCustomModel_Click(object? sender, EventArgs e)
    {
        using var dialog = new OpenFileDialog
        {
            Title = "Eğitilmiş ML.NET Model Dosyasını (.zip) Seçin",
            Filter = "ML.NET Model Dosyası (*.zip)|*.zip|Tüm Dosyalar (*.*)|*.*",
            InitialDirectory = Path.GetDirectoryName(_classifier.ModelFilePath) ?? AppContext.BaseDirectory
        };

        if (dialog.ShowDialog(this) == DialogResult.OK)
        {
            try
            {
                _classifier.LoadModel(dialog.FileName);
                RefreshDatasetSummaryLabels();
                UpdateModelStatusBadge("● Özel Model Yüklendi", isReady: true);
                ShowBanner($"Model dosyası başarıyla yüklendi: {Path.GetFileName(dialog.FileName)}", isError: false);
            }
            catch (Exception ex)
            {
                ShowBanner($"Model yükleme hatası: {ex.Message}", isError: true);
            }
        }
    }

    private void GridResults_SelectionChanged(object? sender, EventArgs e)
    {
        if (_suppressGridSelectionEvent || _gridResults.SelectedRows.Count == 0)
        {
            return;
        }

        int rowIndex = _gridResults.SelectedRows[0].Index;
        if (rowIndex >= 0 && rowIndex < _predictionHistory.Count)
        {
            var selected = _predictionHistory[rowIndex];
            if (File.Exists(selected.ImagePath))
            {
                DisplayImageInPreview(selected.ImagePath);
            }

            RenderPredictionDetails(selected);
        }
    }

    private void DisplayImageInPreview(string imagePath)
    {
        using var fs = new FileStream(imagePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        using var tempImg = Image.FromStream(fs);
        var clonedBitmap = new Bitmap(tempImg);

        var old = _picPreview.Image;
        _picPreview.Image = clonedBitmap;
        old?.Dispose();

        long kb = Math.Max(1, new FileInfo(imagePath).Length / 1024);
        _lblImageMeta.Text = $"Dosya: {Path.GetFileName(imagePath)}  |  Boyut: {clonedBitmap.Width}×{clonedBitmap.Height} px ({kb} KB)";
    }

    private void RenderPredictionDetails(PredictionResult result)
    {
        _lblPredictedCategory.Text = $"Tahmin Edilen Kategori: {result.PredictedDisplayName}";
        _lblConfidenceDetail.Text =
            $"Güven Skoru: %{result.TopConfidencePercent:F1}   |   " +
            $"Çıkarım Süresi: {result.InferenceTimeMs} ms   |   Saat: {result.Timestamp:HH:mm:ss}";

        // Tüm sınıfların olasılık çubuklarını oluştur
        _scoresContainer.SuspendLayout();
        _scoresContainer.Controls.Clear();

        int yOffset = 4;
        int innerWidth = Math.Max(320, _scoresContainer.ClientSize.Width - 24);

        for (int i = 0; i < result.AllClassScores.Count; i++)
        {
            var score = result.AllClassScores[i];
            bool isTop = i == 0;

            var rowPanel = new Panel
            {
                Location = new Point(4, yOffset),
                Size = new Size(innerWidth, 32),
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right,
                BackColor = Color.Transparent
            };

            var lblName = new Label
            {
                Text = $"{i + 1}. {score.DisplayName}",
                Font = new Font("Segoe UI", 9.25f, isTop ? FontStyle.Bold : FontStyle.Regular),
                ForeColor = isTop ? Color.FromArgb(15, 23, 42) : Color.FromArgb(71, 85, 105),
                Location = new Point(0, 5),
                Size = new Size(105, 22),
                TextAlign = ContentAlignment.MiddleLeft
            };

            var lblPct = new Label
            {
                Text = $"%{score.Percentage:F1}",
                Font = new Font("Segoe UI", 9.25f, isTop ? FontStyle.Bold : FontStyle.Regular),
                ForeColor = isTop ? Color.FromArgb(22, 101, 52) : Color.FromArgb(71, 85, 105),
                Location = new Point(innerWidth - 68, 5),
                Size = new Size(66, 22),
                Anchor = AnchorStyles.Top | AnchorStyles.Right,
                TextAlign = ContentAlignment.MiddleRight
            };

            var barTrack = new Panel
            {
                Location = new Point(110, 9),
                Size = new Size(Math.Max(80, innerWidth - 186), 14),
                Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right,
                BackColor = Color.FromArgb(226, 232, 240)
            };

            float clampedRatio = Math.Clamp(score.Probability, 0f, 1f);
            Color fillColor = isTop
                ? Color.FromArgb(22, 163, 74)
                : Color.FromArgb(59, 130, 246);

            barTrack.Paint += (_, pe) =>
            {
                int fillW = (int)Math.Round(barTrack.Width * clampedRatio);
                if (fillW > 0)
                {
                    using var brush = new SolidBrush(fillColor);
                    pe.Graphics.FillRectangle(brush, 0, 0, fillW, barTrack.Height);
                }
            };

            rowPanel.Controls.Add(lblName);
            rowPanel.Controls.Add(barTrack);
            rowPanel.Controls.Add(lblPct);
            _scoresContainer.Controls.Add(rowPanel);

            yOffset += 35;
        }

        _scoresContainer.ResumeLayout();
    }

    private void RefreshResultsGrid(int selectRowIndex)
    {
        _suppressGridSelectionEvent = true;
        _gridResults.Rows.Clear();

        for (int i = 0; i < _predictionHistory.Count; i++)
        {
            var r = _predictionHistory[i];
            _gridResults.Rows.Add(
                i + 1,
                r.FileName,
                r.PredictedDisplayName,
                $"%{r.TopConfidencePercent:F1}",
                $"{r.InferenceTimeMs} ms");
        }

        if (selectRowIndex >= 0 && selectRowIndex < _gridResults.Rows.Count)
        {
            _gridResults.ClearSelection();
            _gridResults.Rows[selectRowIndex].Selected = true;
        }

        _suppressGridSelectionEvent = false;

        if (_predictionHistory.Count == 0)
        {
            _lblBatchSummary.Text = "Toplam Kayıt: 0 görüntü";
        }
        else
        {
            string breakdown = string.Join(" · ",
                _predictionHistory
                    .GroupBy(x => x.PredictedDisplayName)
                    .Select(g => $"{g.Key}: {g.Count()}"));
            _lblBatchSummary.Text = $"Toplam Tahmin: {_predictionHistory.Count} görüntü  ({breakdown})";
        }
    }

    private void PopulateSampleDropdown()
    {
        _suppressSampleComboEvent = true;
        _cmbQuickSamples.Items.Clear();
        _cmbQuickSamples.Items.Add("(Hazır Örnek Seçin)");

        string samplesDir = Path.Combine(AppContext.BaseDirectory, "Assets", "Samples");
        if (Directory.Exists(samplesDir))
        {
            _sampleFiles = Directory.GetFiles(samplesDir)
                .Where(f => new[] { ".jpg", ".jpeg", ".png", ".bmp" }
                    .Contains(Path.GetExtension(f), StringComparer.OrdinalIgnoreCase))
                .OrderBy(Path.GetFileName)
                .ToArray();

            foreach (string file in _sampleFiles)
            {
                _cmbQuickSamples.Items.Add(Path.GetFileName(file));
            }
        }

        _cmbQuickSamples.SelectedIndex = 0;
        _suppressSampleComboEvent = false;
    }

    private void SyncSampleDropdownSelection(string imagePath)
    {
        int matchIdx = Array.FindIndex(_sampleFiles, f =>
            string.Equals(Path.GetFileName(f), Path.GetFileName(imagePath), StringComparison.OrdinalIgnoreCase));

        _suppressSampleComboEvent = true;
        _cmbQuickSamples.SelectedIndex = matchIdx >= 0 ? matchIdx + 1 : 0;
        _suppressSampleComboEvent = false;
    }

    private void RefreshDatasetSummaryLabels()
    {
        var summary = _classifier.GetDatasetSummary();
        if (summary.Count == 0)
        {
            _lblDatasetSummary.Text = "Eğitim Veri Seti: Kategori bulunamadı";
        }
        else
        {
            int total = summary.Sum(s => s.ImageCount);
            string cats = string.Join(" · ", summary.Select(s => $"{s.DisplayName}:{s.ImageCount}"));
            _lblDatasetSummary.Text = $"Eğitim Kümesi ({total}): {cats}";
        }

        bool exists = File.Exists(_classifier.ModelFilePath);
        string sizeText = exists
            ? $"{new FileInfo(_classifier.ModelFilePath).Length / (1024.0 * 1024.0):F2} MB"
            : "Henüz oluşturulmadı";
        _lblModelPathInfo.Text = $"Aktif Model: {Path.GetFileName(_classifier.ModelFilePath)} ({sizeText})";
    }

    private void SetControlsBusy(bool busy, string statusText)
    {
        _btnSelectImage.Enabled = !busy;
        _cmbQuickSamples.Enabled = !busy;
        _btnBatchFolder.Enabled = !busy;
        _btnExportResults.Enabled = !busy;
        _btnTrainModel.Enabled = !busy;
        _btnLoadCustomModel.Enabled = !busy;
        Cursor = busy ? Cursors.WaitCursor : Cursors.Default;
        UpdateModelStatusBadge(statusText, isReady: !busy && _classifier.IsModelLoaded);
    }

    private void UpdateModelStatusBadge(string text, bool isReady)
    {
        _lblModelStatus.Text = text;
        _lblModelStatus.ForeColor = isReady
            ? Color.FromArgb(74, 222, 128)
            : Color.FromArgb(250, 204, 21);
    }

    private static Button CreateToolbarButton(string text, Size size, Color backColor)
    {
        var btn = new Button
        {
            Text = text,
            Size = size,
            FlatStyle = FlatStyle.Flat,
            BackColor = backColor,
            ForeColor = Color.White,
            Font = new Font("Segoe UI", 9f, FontStyle.Bold),
            Cursor = Cursors.Hand,
            Margin = new Padding(0, 1, 8, 0)
        };
        btn.FlatAppearance.BorderSize = 0;
        return btn;
    }

    private static Panel CreateCardPanel(Padding padding)
    {
        var card = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.White,
            Padding = padding
        };
        card.Paint += (_, e) =>
        {
            using var pen = new Pen(Color.FromArgb(203, 213, 225), 1);
            e.Graphics.DrawRectangle(pen, 0, 0, card.Width - 1, card.Height - 1);
        };
        return card;
    }

    private static DataGridView CreateResultsGrid()
    {
        var grid = new DataGridView
        {
            Dock = DockStyle.Fill,
            ReadOnly = true,
            AllowUserToAddRows = false,
            AllowUserToDeleteRows = false,
            AllowUserToResizeRows = false,
            RowHeadersVisible = false,
            MultiSelect = false,
            SelectionMode = DataGridViewSelectionMode.FullRowSelect,
            AutoSizeColumnsMode = DataGridViewAutoSizeColumnsMode.Fill,
            BackgroundColor = Color.White,
            BorderStyle = BorderStyle.FixedSingle,
            CellBorderStyle = DataGridViewCellBorderStyle.SingleHorizontal,
            GridColor = Color.FromArgb(226, 232, 240),
            EnableHeadersVisualStyles = false,
            Margin = new Padding(0, 4, 0, 4)
        };

        grid.ColumnHeadersDefaultCellStyle = new DataGridViewCellStyle
        {
            BackColor = Color.FromArgb(241, 245, 249),
            ForeColor = Color.FromArgb(30, 41, 59),
            Font = new Font("Segoe UI", 9f, FontStyle.Bold),
            SelectionBackColor = Color.FromArgb(241, 245, 249),
            SelectionForeColor = Color.FromArgb(30, 41, 59),
            Padding = new Padding(4)
        };
        grid.ColumnHeadersHeight = 30;
        grid.ColumnHeadersHeightSizeMode = DataGridViewColumnHeadersHeightSizeMode.DisableResizing;

        grid.DefaultCellStyle = new DataGridViewCellStyle
        {
            BackColor = Color.White,
            ForeColor = Color.FromArgb(30, 41, 59),
            SelectionBackColor = Color.FromArgb(219, 234, 254),
            SelectionForeColor = Color.FromArgb(30, 58, 138),
            Font = new Font("Segoe UI", 9f),
            Padding = new Padding(4, 2, 4, 2)
        };
        grid.RowTemplate.Height = 26;

        grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "ColNo", HeaderText = "#", FillWeight = 10 });
        grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "ColFile", HeaderText = "Dosya Adı", FillWeight = 37 });
        grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "ColPred", HeaderText = "Tahmin Edilen", FillWeight = 22 });
        grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "ColConf", HeaderText = "Güven (%)", FillWeight = 18 });
        grid.Columns.Add(new DataGridViewTextBoxColumn { Name = "ColTime", HeaderText = "Süre", FillWeight = 13 });

        return grid;
    }
}
