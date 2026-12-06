using Microsoft.ML.Data;

namespace ImageClassifier.Models;

/// <summary>
/// ML.NET eğitim ve tahmin hattına (pipeline) girdi olarak verilen görüntü verisi modeli.
/// </summary>
public sealed class ImageInputData
{
    /// <summary>
    /// Disk üzerindeki görüntü dosyasının tam yolu.
    /// </summary>
    [LoadColumn(0)]
    public string ImagePath { get; set; } = string.Empty;

    /// <summary>
    /// Eğitim aşamasında görüntünün ait olduğu gerçek kategori etiketi.
    /// </summary>
    [LoadColumn(1)]
    public string Label { get; set; } = string.Empty;
}
