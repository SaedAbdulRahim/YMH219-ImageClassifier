namespace ImageClassifier.Models;

/// <summary>
/// Veri setindeki her bir görüntü kategorisinin adını ve örnek sayısını temsil eder.
/// </summary>
public sealed class CategorySampleSummary
{
    public string CategoryKey { get; init; } = string.Empty;

    public string DisplayName { get; init; } = string.Empty;

    public int ImageCount { get; init; }
}
