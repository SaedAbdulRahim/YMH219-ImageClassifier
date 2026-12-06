namespace ImageClassifier.Models;

/// <summary>
/// ML.NET model eğitimi tamamlandığında üretilen doğruluk ve süre metriklerini kapsüller.
/// </summary>
public sealed class ModelTrainingSummary
{
    public int CategoryCount { get; init; }

    public int TotalImageCount { get; init; }

    public double MacroAccuracy { get; init; }

    public double MicroAccuracy { get; init; }

    public TimeSpan TrainingDuration { get; init; }

    public string ModelFilePath { get; init; } = string.Empty;

    public DateTime TrainedAt { get; init; } = DateTime.Now;
}
