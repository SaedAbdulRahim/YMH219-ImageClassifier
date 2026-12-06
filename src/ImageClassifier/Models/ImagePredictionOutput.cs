using Microsoft.ML.Data;

namespace ImageClassifier.Models;

/// <summary>
/// ML.NET PredictionEngine tarafından döndürülen ham sınıflandırma çıktısı.
/// </summary>
public sealed class ImagePredictionOutput
{
    /// <summary>
    /// Modelin en yüksek olasılıkla tahmin ettiği kategori anahtarı.
    /// </summary>
    [ColumnName("PredictedLabel")]
    public string PredictedLabel { get; set; } = string.Empty;

    /// <summary>
    /// Eğitim kümesindeki tüm sınıflara ait olasılık (güven) skorları dizisi.
    /// </summary>
    [ColumnName("Score")]
    public float[] Score { get; set; } = Array.Empty<float>();
}
