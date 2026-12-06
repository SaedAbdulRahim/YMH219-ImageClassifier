using System.Diagnostics;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.Image;
using ImageClassifier.Models;

namespace ImageClassifier.Services;

/// <summary>
/// ML.NET (ImageAnalytics + SqueezeNet 1.1 ONNX Transfer Learning + LbfgsMaximumEntropy)
/// kullanarak çok sınıflı görüntü eğitimi, model yükleme ve tahmin işlemlerini yöneten servis sınıfı.
/// </summary>
public sealed class MlNetImageClassifierService : IImageClassifierService
{
    private static readonly HashSet<string> SupportedExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".jpg", ".jpeg", ".png", ".bmp"
    };

    private static readonly Dictionary<string, string> TurkishCategoryNames = new(StringComparer.OrdinalIgnoreCase)
    {
        ["Araba"] = "Araba",
        ["Cicek"] = "Çiçek",
        ["Kedi"] = "Kedi",
        ["Kopek"] = "Köpek",
        ["Ucak"] = "Uçak",
        ["Bisiklet"] = "Bisiklet"
    };

    private readonly MLContext _mlContext;
    private readonly string _backboneOnnxPath;
    private readonly object _syncLock = new();

    private ITransformer? _loadedModel;
    private PredictionEngine<ImageInputData, ImagePredictionOutput>? _predictionEngine;
    private string[] _slotCategoryKeys = Array.Empty<string>();
    private bool _disposed;

    public bool IsModelLoaded
    {
        get
        {
            lock (_syncLock)
            {
                return _predictionEngine is not null;
            }
        }
    }

    public string ModelFilePath { get; private set; }

    public string DatasetDirectory { get; }

    public MlNetImageClassifierService(string datasetDirectory, string modelFilePath, string backboneOnnxPath)
    {
        DatasetDirectory = datasetDirectory ?? throw new ArgumentNullException(nameof(datasetDirectory));
        ModelFilePath = modelFilePath ?? throw new ArgumentNullException(nameof(modelFilePath));
        _backboneOnnxPath = backboneOnnxPath ?? throw new ArgumentNullException(nameof(backboneOnnxPath));
        _mlContext = new MLContext(seed: 42);
    }

    /// <summary>
    /// Eğitim veri seti klasöründeki kategorileri ve her kategorideki geçerli görüntü sayısını döndürür.
    /// </summary>
    public IReadOnlyList<CategorySampleSummary> GetDatasetSummary()
    {
        if (!Directory.Exists(DatasetDirectory))
        {
            return Array.Empty<CategorySampleSummary>();
        }

        var summaries = new List<CategorySampleSummary>();
        foreach (string dir in Directory.GetDirectories(DatasetDirectory).OrderBy(Path.GetFileName))
        {
            string key = Path.GetFileName(dir);
            int count = Directory.EnumerateFiles(dir)
                .Count(f => SupportedExtensions.Contains(Path.GetExtension(f)));

            if (count > 0)
            {
                summaries.Add(new CategorySampleSummary
                {
                    CategoryKey = key,
                    DisplayName = FormatCategoryDisplayName(key),
                    ImageCount = count
                });
            }
        }

        return summaries;
    }

    /// <summary>
    /// Dataset klasöründeki etiketli görüntülerle ML.NET transfer öğrenme hattını eğitir,
    /// çapraz doğrulama metriklerini hesaplar ve modeli .zip olarak kaydeder.
    /// </summary>
    public ModelTrainingSummary TrainAndSaveModel()
    {
        ThrowIfDisposed();

        if (!Directory.Exists(DatasetDirectory))
        {
            throw new DirectoryNotFoundException(
                $"Eğitim veri seti klasörü bulunamadı: {DatasetDirectory}");
        }

        if (!File.Exists(_backboneOnnxPath))
        {
            throw new FileNotFoundException(
                $"Derin özellik çıkarıcı omurga modeli bulunamadı: {_backboneOnnxPath}",
                _backboneOnnxPath);
        }

        var trainingSamples = LoadLabeledSamplesFromDataset(out int categoryCount);
        if (categoryCount < 2)
        {
            throw new InvalidOperationException(
                "Model eğitimi için Dataset klasöründe en az 2 farklı kategori bulunmalıdır.");
        }

        if (trainingSamples.Count < categoryCount * 2)
        {
            throw new InvalidOperationException(
                "Sağlıklı model eğitimi için her kategoride en az 2 geçerli görüntü bulunmalıdır.");
        }

        var sw = Stopwatch.StartNew();

        // Veriyi karıştırarak (shuffle) eğitim ve çapraz doğrulama dengesini sağlıyoruz
        var shuffledData = _mlContext.Data.ShuffleRows(
            _mlContext.Data.LoadFromEnumerable(trainingSamples),
            seed: 42);

        // 1. Aşama: Görüntü yükleme, yeniden boyutlandırma (224x224), piksel normalizasyonu ve SqueezeNet 1.1 derin özellik çıkarımı
        var featureExtractionPipeline = _mlContext.Transforms.Conversion
            .MapValueToKey(outputColumnName: "LabelKey", inputColumnName: nameof(ImageInputData.Label))
            .Append(_mlContext.Transforms.LoadImages(
                outputColumnName: "RawImage",
                imageFolder: string.Empty,
                inputColumnName: nameof(ImageInputData.ImagePath)))
            .Append(_mlContext.Transforms.ResizeImages(
                outputColumnName: "ResizedImage",
                imageWidth: 224,
                imageHeight: 224,
                inputColumnName: "RawImage",
                resizing: ImageResizingEstimator.ResizingKind.IsoCrop))
            .Append(_mlContext.Transforms.ExtractPixels(
                outputColumnName: "data",
                inputColumnName: "ResizedImage",
                colorsToExtract: ImagePixelExtractingEstimator.ColorBits.Rgb,
                interleavePixelColors: false,
                offsetImage: 114f,
                scaleImage: 1f / 57.63f))
            .Append(_mlContext.Transforms.ApplyOnnxModel(
                outputColumnNames: new[] { "squeezenet0_flatten0_reshape0" },
                inputColumnNames: new[] { "data" },
                modelFile: _backboneOnnxPath));

        // 2. Aşama: Çok sınıflı L-BFGS Maximum Entropy (Softmax) sınıflandırıcı
        var classificationTrainer = _mlContext.MulticlassClassification.Trainers
            .LbfgsMaximumEntropy(
                labelColumnName: "LabelKey",
                featureColumnName: "squeezenet0_flatten0_reshape0")
            .Append(_mlContext.Transforms.Conversion.MapKeyToValue(
                outputColumnName: "PredictedLabel",
                inputColumnName: "PredictedLabel"));

        // Önce derin özellikleri tek seferde çıkarıp 5-katlı çapraz doğrulama (Cross-Validation) doğruluğunu ölçüyoruz
        using var featurizerTransformer = featureExtractionPipeline.Fit(shuffledData);
        var featurizedData = featurizerTransformer.Transform(shuffledData);

        int folds = Math.Min(5, trainingSamples.Count / categoryCount);
        double macroAccuracy = 1.0;
        double microAccuracy = 1.0;

        if (folds >= 2)
        {
            var cvResults = _mlContext.MulticlassClassification.CrossValidate(
                data: featurizedData,
                estimator: classificationTrainer,
                numberOfFolds: folds,
                labelColumnName: "LabelKey",
                seed: 42);

            macroAccuracy = cvResults.Average(r => r.Metrics.MacroAccuracy);
            microAccuracy = cvResults.Average(r => r.Metrics.MicroAccuracy);
        }

        // Tam uçtan uca hattı (görüntü yolundan kategori tahminine) eğitip tek bir .zip dosyası olarak kaydediyoruz
        var fullPipeline = featureExtractionPipeline.Append(classificationTrainer);
        var trainedModel = fullPipeline.Fit(shuffledData);

        string? modelDir = Path.GetDirectoryName(ModelFilePath);
        if (!string.IsNullOrEmpty(modelDir))
        {
            Directory.CreateDirectory(modelDir);
        }

        lock (_syncLock)
        {
            ReleaseLoadedModelUnsafe();
            _mlContext.Model.Save(trainedModel, shuffledData.Schema, ModelFilePath);
            (trainedModel as IDisposable)?.Dispose();
            LoadModelInternalUnsafe(ModelFilePath);
        }

        sw.Stop();

        return new ModelTrainingSummary
        {
            CategoryCount = categoryCount,
            TotalImageCount = trainingSamples.Count,
            MacroAccuracy = macroAccuracy,
            MicroAccuracy = microAccuracy,
            TrainingDuration = sw.Elapsed,
            ModelFilePath = ModelFilePath,
            TrainedAt = DateTime.Now
        };
    }

    /// <summary>
    /// Kaydedilmiş ML.NET (.zip) modelini diskten yükler ve PredictionEngine nesnesini hazırlar.
    /// </summary>
    public void LoadModel(string? customModelPath = null)
    {
        ThrowIfDisposed();

        string targetPath = string.IsNullOrWhiteSpace(customModelPath) ? ModelFilePath : customModelPath;
        if (!File.Exists(targetPath))
        {
            throw new FileNotFoundException(
                $"Eğitilmiş ML.NET model dosyası bulunamadı: {targetPath}. Lütfen önce 'Modeli Eğit' butonunu kullanın.",
                targetPath);
        }

        lock (_syncLock)
        {
            LoadModelInternalUnsafe(targetPath);
            ModelFilePath = targetPath;
        }
    }

    /// <summary>
    /// Tek bir görüntü dosyasını doğrulayarak tahmin edilen etiketi ve tüm sınıfların güven skorlarını döndürür.
    /// </summary>
    public PredictionResult PredictSingleImage(string imagePath)
    {
        ThrowIfDisposed();
        ValidateImageFile(imagePath);

        lock (_syncLock)
        {
            if (_predictionEngine is null)
            {
                throw new InvalidOperationException(
                    "Model henüz yüklenmedi. Tahmin yapmadan önce modeli yükleyin veya eğitin.");
            }

            var sw = Stopwatch.StartNew();
            var rawOutput = _predictionEngine.Predict(new ImageInputData { ImagePath = imagePath });
            sw.Stop();

            if (string.IsNullOrWhiteSpace(rawOutput.PredictedLabel) || rawOutput.Score.Length == 0)
            {
                throw new InvalidOperationException("Model geçerli bir tahmin çıktısı üretemedi.");
            }

            float[] probabilities = NormalizeProbabilities(rawOutput.Score);
            var classScores = new List<ClassConfidenceScore>(probabilities.Length);

            for (int i = 0; i < probabilities.Length; i++)
            {
                string key = i < _slotCategoryKeys.Length
                    ? _slotCategoryKeys[i]
                    : $"Sinif_{i + 1}";

                classScores.Add(new ClassConfidenceScore
                {
                    CategoryKey = key,
                    DisplayName = FormatCategoryDisplayName(key),
                    Probability = probabilities[i]
                });
            }

            var orderedScores = classScores
                .OrderByDescending(s => s.Probability)
                .ToList();

            var topScore = orderedScores.First();

            return new PredictionResult
            {
                ImagePath = imagePath,
                PredictedCategoryKey = rawOutput.PredictedLabel,
                PredictedDisplayName = FormatCategoryDisplayName(rawOutput.PredictedLabel),
                TopConfidencePercent = topScore.Percentage,
                InferenceTimeMs = Math.Max(1, sw.ElapsedMilliseconds),
                Timestamp = DateTime.Now,
                AllClassScores = orderedScores
            };
        }
    }

    /// <summary>
    /// Seçilen klasördeki tüm desteklenen görüntüleri toplu olarak sınıflandırır;
    /// bozuk dosyaları atlayarak hata listesine kaydeder.
    /// </summary>
    public IReadOnlyList<PredictionResult> PredictFolder(
        string folderPath,
        out List<string> skippedErrors,
        IProgress<(int current, int total, string fileName)>? progress = null)
    {
        ThrowIfDisposed();
        skippedErrors = new List<string>();

        if (string.IsNullOrWhiteSpace(folderPath) || !Directory.Exists(folderPath))
        {
            throw new DirectoryNotFoundException($"Seçilen klasör bulunamadı: {folderPath}");
        }

        string[] candidateFiles = Directory.GetFiles(folderPath, "*.*", SearchOption.TopDirectoryOnly)
            .Where(f => SupportedExtensions.Contains(Path.GetExtension(f)))
            .OrderBy(Path.GetFileName)
            .ToArray();

        if (candidateFiles.Length == 0)
        {
            throw new InvalidOperationException(
                "Seçilen klasörde desteklenen biçimde (.jpg, .jpeg, .png, .bmp) görüntü dosyası bulunamadı.");
        }

        var results = new List<PredictionResult>(candidateFiles.Length);
        for (int i = 0; i < candidateFiles.Length; i++)
        {
            string file = candidateFiles[i];
            progress?.Report((i + 1, candidateFiles.Length, Path.GetFileName(file)));

            try
            {
                results.Add(PredictSingleImage(file));
            }
            catch (Exception ex)
            {
                skippedErrors.Add($"{Path.GetFileName(file)}: {ex.Message}");
            }
        }

        return results;
    }

    public string FormatCategoryDisplayName(string categoryKey)
    {
        if (string.IsNullOrWhiteSpace(categoryKey))
        {
            return "Bilinmeyen";
        }

        return TurkishCategoryNames.TryGetValue(categoryKey.Trim(), out string? trName)
            ? trName
            : categoryKey.Trim();
    }

    private List<ImageInputData> LoadLabeledSamplesFromDataset(out int validCategoryCount)
    {
        var samples = new List<ImageInputData>();
        validCategoryCount = 0;

        foreach (string categoryDir in Directory.GetDirectories(DatasetDirectory).OrderBy(Path.GetFileName))
        {
            string label = Path.GetFileName(categoryDir);
            int addedInCategory = 0;

            foreach (string filePath in Directory.EnumerateFiles(categoryDir))
            {
                if (!SupportedExtensions.Contains(Path.GetExtension(filePath)))
                {
                    continue;
                }

                try
                {
                    ValidateImageFile(filePath);
                    samples.Add(new ImageInputData
                    {
                        ImagePath = filePath,
                        Label = label
                    });
                    addedInCategory++;
                }
                catch
                {
                    // Bozuk eğitim dosyası varsa güvenli şekilde atla
                }
            }

            if (addedInCategory > 0)
            {
                validCategoryCount++;
            }
        }

        return samples;
    }

    private static void ValidateImageFile(string imagePath)
    {
        if (string.IsNullOrWhiteSpace(imagePath))
        {
            throw new ArgumentException("Görüntü dosya yolu boş olamaz.", nameof(imagePath));
        }

        if (!File.Exists(imagePath))
        {
            throw new FileNotFoundException($"Seçilen görüntü dosyası bulunamadı: {imagePath}", imagePath);
        }

        string ext = Path.GetExtension(imagePath);
        if (!SupportedExtensions.Contains(ext))
        {
            throw new NotSupportedException(
                $"Desteklenmeyen dosya uzantısı ({ext}). Lütfen JPG, JPEG, PNG veya BMP biçiminde bir görüntü seçin.");
        }

        var info = new FileInfo(imagePath);
        if (info.Length == 0)
        {
            throw new InvalidDataException("Seçilen dosya boş (0 bayt) olduğu için işlenemedi.");
        }

        try
        {
            using var fs = new FileStream(imagePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            using var img = Image.FromStream(fs, useEmbeddedColorManagement: false, validateImageData: true);
            if (img.Width <= 0 || img.Height <= 0)
            {
                throw new InvalidDataException("Görüntü boyutları geçersiz.");
            }
        }
        catch (Exception ex) when (ex is not InvalidDataException)
        {
            throw new InvalidDataException(
                $"Dosya bozuk veya geçerli bir görüntü verisi içermiyor: {Path.GetFileName(imagePath)}", ex);
        }
    }

    private void LoadModelInternalUnsafe(string modelPath)
    {
        ITransformer loaded;
        DataViewSchema inputSchema;

        try
        {
            loaded = _mlContext.Model.Load(modelPath, out inputSchema);
        }
        catch (Exception ex)
        {
            throw new InvalidDataException(
                $"ML.NET model dosyası bozuk veya uyumsuz ({Path.GetFileName(modelPath)}): {ex.Message}", ex);
        }

        var engine = _mlContext.Model.CreatePredictionEngine<ImageInputData, ImagePredictionOutput>(loaded);

        string[] slotKeys = Array.Empty<string>();
        var outputSchema = loaded.GetOutputSchema(inputSchema);
        var scoreColumn = outputSchema.GetColumnOrNull("Score");
        if (scoreColumn.HasValue)
        {
            VBuffer<ReadOnlyMemory<char>> slotNames = default;
            scoreColumn.Value.GetSlotNames(ref slotNames);
            slotKeys = slotNames.DenseValues().Select(v => v.ToString()).ToArray();
        }

        ReleaseLoadedModelUnsafe();
        _loadedModel = loaded;
        _predictionEngine = engine;
        _slotCategoryKeys = slotKeys;
    }

    private static float[] NormalizeProbabilities(float[] rawScores)
    {
        if (rawScores.Length == 0)
        {
            return Array.Empty<float>();
        }

        bool alreadyProbabilities = rawScores.All(s => !float.IsNaN(s) && s >= 0f && s <= 1.001f);
        float sum = rawScores.Sum();

        if (alreadyProbabilities && MathF.Abs(sum - 1f) < 0.05f && sum > 0f)
        {
            return rawScores.Select(s => s / sum).ToArray();
        }

        float max = rawScores.Max();
        float[] exp = rawScores.Select(s => MathF.Exp(s - max)).ToArray();
        float expSum = exp.Sum();
        return expSum > 0f
            ? exp.Select(e => e / expSum).ToArray()
            : Enumerable.Repeat(1f / rawScores.Length, rawScores.Length).ToArray();
    }

    private void ReleaseLoadedModelUnsafe()
    {
        _predictionEngine?.Dispose();
        _predictionEngine = null;

        (_loadedModel as IDisposable)?.Dispose();
        _loadedModel = null;
        _slotCategoryKeys = Array.Empty<string>();
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        lock (_syncLock)
        {
            ReleaseLoadedModelUnsafe();
            _disposed = true;
        }
    }
}
