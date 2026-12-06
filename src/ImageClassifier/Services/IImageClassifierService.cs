using ImageClassifier.Models;

namespace ImageClassifier.Services;

/// <summary>
/// Görüntü sınıflandırma motoru için nesne tabanlı soyutlama arayüzü.
/// </summary>
public interface IImageClassifierService : IDisposable
{
    bool IsModelLoaded { get; }

    string ModelFilePath { get; }

    string DatasetDirectory { get; }

    IReadOnlyList<CategorySampleSummary> GetDatasetSummary();

    ModelTrainingSummary TrainAndSaveModel();

    void LoadModel(string? customModelPath = null);

    PredictionResult PredictSingleImage(string imagePath);

    IReadOnlyList<PredictionResult> PredictFolder(
        string folderPath,
        out List<string> skippedErrors,
        IProgress<(int current, int total, string fileName)>? progress = null);

    string FormatCategoryDisplayName(string categoryKey);
}
