using System.Globalization;
using System.Text;
using ImageClassifier.Models;

namespace ImageClassifier.Services;

/// <summary>
/// Tekli veya toplu görüntü tahmin sonuçlarını .txt ya da .csv biçiminde dışa aktaran yardımcı sınıf.
/// </summary>
public sealed class PredictionReportExporter
{
    /// <summary>
    /// Verilen tahmin sonuçlarını dosya uzantısına göre (.csv veya .txt) UTF-8 kodlamasıyla diske kaydeder.
    /// </summary>
    public void Export(string filePath, IReadOnlyList<PredictionResult> results)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("Kayıt dosya yolu boş olamaz.", nameof(filePath));
        }

        if (results is null || results.Count == 0)
        {
            throw new InvalidOperationException("Kaydedilecek herhangi bir tahmin sonucu bulunmuyor.");
        }

        string? dir = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }

        string ext = Path.GetExtension(filePath);
        if (string.Equals(ext, ".csv", StringComparison.OrdinalIgnoreCase))
        {
            WriteCsv(filePath, results);
        }
        else
        {
            WriteFormattedText(filePath, results);
        }
    }

    private static void WriteCsv(string filePath, IReadOnlyList<PredictionResult> results)
    {
        using var writer = new StreamWriter(filePath, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
        writer.WriteLine("Sira;DosyaAdi;TahminEdilenKategori;GuvenSkoruYuzde;SureMs;TarihSaat;TumSinifDagilimi;DosyaYolu");

        for (int i = 0; i < results.Count; i++)
        {
            var r = results[i];
            string allScores = string.Join(" | ", r.AllClassScores.Select(
                s => $"{s.DisplayName}: %{s.Percentage.ToString("F1", CultureInfo.InvariantCulture)}"));

            writer.WriteLine(string.Join(";",
                i + 1,
                EscapeCsv(r.FileName),
                EscapeCsv(r.PredictedDisplayName),
                r.TopConfidencePercent.ToString("F2", CultureInfo.InvariantCulture),
                r.InferenceTimeMs,
                r.Timestamp.ToString("yyyy-MM-dd HH:mm:ss"),
                EscapeCsv(allScores),
                EscapeCsv(r.ImagePath)));
        }
    }

    private static void WriteFormattedText(string filePath, IReadOnlyList<PredictionResult> results)
    {
        using var writer = new StreamWriter(filePath, append: false, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
        writer.WriteLine("======================================================================");
        writer.WriteLine("  YMH219 - ML.NET GÖRÜNTÜ SINIFLANDIRMA TAHMİN RAPORU");
        writer.WriteLine($"  Oluşturulma Tarihi : {DateTime.Now:dd.MM.yyyy HH:mm:ss}");
        writer.WriteLine($"  Toplam Görüntü     : {results.Count} adet");
        writer.WriteLine("======================================================================");
        writer.WriteLine();

        var grouped = results
            .GroupBy(r => r.PredictedDisplayName)
            .OrderByDescending(g => g.Count());

        writer.WriteLine("Kategori Bazlı Özet:");
        foreach (var group in grouped)
        {
            double avgConf = group.Average(x => x.TopConfidencePercent);
            writer.WriteLine($"  - {group.Key,-12}: {group.Count()} görüntü (Ortalama Güven: %{avgConf:F1})");
        }

        writer.WriteLine();
        writer.WriteLine("Detaylı Tahmin Listesi:");
        writer.WriteLine("----------------------------------------------------------------------");

        for (int i = 0; i < results.Count; i++)
        {
            var r = results[i];
            string distribution = string.Join(", ", r.AllClassScores.Select(s => $"{s.DisplayName} %{s.Percentage:F1}"));
            writer.WriteLine($"[{i + 1:D2}] Dosya     : {r.FileName}");
            writer.WriteLine($"     Tahmin    : {r.PredictedDisplayName} (Güven Skoru: %{r.TopConfidencePercent:F1} | {r.InferenceTimeMs} ms)");
            writer.WriteLine($"     Dağılım   : {distribution}");
            writer.WriteLine($"     Tam Yol   : {r.ImagePath}");
            writer.WriteLine("----------------------------------------------------------------------");
        }
    }

    private static string EscapeCsv(string value)
    {
        if (value.Contains(';') || value.Contains('"') || value.Contains('\n'))
        {
            return $"\"{value.Replace("\"", "\"\"")}\"";
        }

        return value;
    }
}
