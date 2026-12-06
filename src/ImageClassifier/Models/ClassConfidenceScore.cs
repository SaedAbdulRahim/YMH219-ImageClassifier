namespace ImageClassifier.Models;

/// <summary>
/// Tek bir kategori için hesaplanan olasılık (güven skoru) bilgisini kapsüller.
/// </summary>
public sealed class ClassConfidenceScore
{
    public string CategoryKey { get; init; } = string.Empty;

    public string DisplayName { get; init; } = string.Empty;

    /// <summary>
    /// 0.0 ile 1.0 arasındaki olasılık değeri.
    /// </summary>
    public float Probability { get; init; }

    /// <summary>
    /// 0 ile 100 arasındaki yüzdesel güven skoru.
    /// </summary>
    public float Percentage => Probability * 100f;

    public override string ToString() => $"{DisplayName}: %{Percentage:F1}";
}
