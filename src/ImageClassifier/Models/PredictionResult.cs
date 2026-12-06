namespace ImageClassifier.Models;

/// <summary>
/// Bir görüntü üzerinde yapılan ML.NET sınıflandırma işleminin tüm detaylarını tutan sonuç nesnesi.
/// </summary>
public sealed class PredictionResult
{
    public string ImagePath { get; init; } = string.Empty;

    public string FileName => Path.GetFileName(ImagePath);

    public string PredictedCategoryKey { get; init; } = string.Empty;

    public string PredictedDisplayName { get; init; } = string.Empty;

    public float TopConfidencePercent { get; init; }

    public long InferenceTimeMs { get; init; }

    public DateTime Timestamp { get; init; } = DateTime.Now;

    /// <summary>
    /// Tüm kategorilerin büyükten küçüğe sıralanmış güven skorları listesi.
    /// </summary>
    public IReadOnlyList<ClassConfidenceScore> AllClassScores { get; init; } = Array.Empty<ClassConfidenceScore>();
}
