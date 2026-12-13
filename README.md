# Hibrit Derin Öğrenme ile Araç Sınıflandırma (MobileNetV2 + ResNet50V2)

Modifiye edilmiş ve fabrikasyon (standart) araçları görsel olarak ayırt etmek üzere **MobileNetV2** ve **ResNet50V2** mimarilerinin paralel olarak birleştirildiği Transfer Öğrenme (Transfer Learning) tabanlı derin öğrenme projesi ve akademik çalışması.

## Öne Çıkan Sonuçlar
- **Veri Seti:** 293 özgün görsel (143 Stanford Cars standart + 150 web kazıma modifiyeli araç)
- **Doğrulama Ayrımı & Veri Artırma:** %70 Eğitim / %30 Doğrulama, döndürme, kaydırma, yakınlaştırma ve parlaklık artırma
- **Başarım:** **0.955 ROC-AUC** skoru

## Depo İçeriği
- `Araba_Modifiyesi_Algilama_Sistemi.ipynb` — Google Colab / Jupyter Notebook kaynak dosyası
- `train_hybrid_mobilenetv2_resnet50v2.py` — Model mimarisi, eğitim ve ROC-AUC değerlendirme Python betiği
- `Hibrit_Derin_Ogrenme_Arac_Siniflandirma_Makalesi.docx` — APA 7 uyumlu tam metin akademik makale (tablolar ve grafikler dahil)
- `Hibrit_Derin_Ogrenme_Arac_Siniflandirma_Makalesi.md` — Makalenin Markdown sürümü
- `Egitim_Gecmisi_Tablosu.csv` — 15 epokluk eğitim ve doğrulama metrikleri
- `Figur1_Egitim_Grafikleri.png` & `Figur2_ROC_Egrisi.png` — Eğitim ve ROC-AUC eğrisi grafikleri

**Geliştirici:** Berkay Akbulut — Balıkesir Üniversitesi Meslek Yüksekokulu, Bilgisayar Programcılığı
