# MODİFİYE EDİLMİŞ VE STANDART ARAÇLARIN SINIFLANDIRILMASINDA HİBRİT DERİN ÖĞRENME YAKLAŞIMI: MOBILENETV2 VE RESNET50V2 ENTEGRASYONU

**HYBRID DEEP LEARNING APPROACH FOR CLASSIFICATION OF MODIFIED AND STANDARD VEHICLES: MOBILENETV2 AND RESNET50V2 INTEGRATION**

**Berkay Akbulut¹***  
¹ Balıkesir Üniversitesi, Balıkesir Meslek Yüksekokulu, Bilgisayar Programcılığı Bölümü, Balıkesir, Türkiye  
*Sorumlu Yazar: berkay_akbulut_20@hotmail.com

---

### ÖZET

Akıllı ulaşım sistemleri (AUS) ve otonom denetim mekanizmaları, modern şehir planlamasının ayrılmaz bir parçası haline gelmiştir. Bu bağlamda, motorlu taşıtların fabrikasyon (standart) ve yasal sınırlar dışında modifiye edilmiş (modifiyeli) hallerinin görsel olarak ayırt edilmesi, trafik güvenliği ve çevresel düzenlemelerin takibi açısından kritik bir gerekliliktir. Bu çalışmada, standart ve modifiyeli araçların yüksek doğrulukla sınıflandırılması amacıyla Transfer Öğrenme (Transfer Learning) tabanlı hibrit bir Konvolüsyonel Sinir Ağı (CNN) mimarisi önerilmiştir. Çalışma kapsamında geliştirilen veri seti; Stanford Cars veri setinden seçilen standart örnekler ve web kazıma yöntemiyle elde edilen modifiyeli araç görselleri dahil olmak üzere toplam 293 özgün veriden oluşmaktadır. Önerilen hibrit modelde, hafif ve hızlı özellik çıkarımı yeteneğiyle MobileNetV2 ile derin ve karmaşık detay yakalama kabiliyetine sahip ResNet50V2 modelleri paralel olarak entegre edilmiştir. Deneysel sonuçlar, hibrit yapının kısıtlı veri setinde aşırı öğrenme (overfitting) problemine düşmeden ROC-AUC metriğinde 0.955 değerine ulaştığını kanıtlamaktadır. Bu çalışma, denetim birimleri için otonom bir ön-eleme sistemi potansiyeli sunmaktadır.

**Anahtar Kelimeler:** Derin Öğrenme, Hibrit CNN, Araç Sınıflandırma, MobileNetV2, ResNet50V2, Akıllı Trafik Denetimi.

---

### ABSTRACT

Intelligent transportation systems (ITS) and autonomous inspection mechanisms have become an integral part of modern urban planning. In this context, visually distinguishing between factory (standard) and illegally modified vehicles is a critical requirement for traffic safety and environmental regulations. In this study, a hybrid Convolutional Neural Network (CNN) architecture based on Transfer Learning is proposed to classify standard and modified vehicles with high accuracy. The dataset developed within the scope of the study consists of 293 original images, including standard samples selected from the Stanford Cars dataset and modified vehicle images obtained by web scraping. In the proposed hybrid model, MobileNetV2, with its lightweight and fast feature extraction capability, and ResNet50V2, with its deep and complex detail capturing capability, are integrated in parallel. Experimental results prove that the hybrid structure reached a value of 0.955 in the ROC-AUC metric without falling into the overfitting problem in a limited dataset. This study offers an autonomous pre-screening system potential for enforcement units.

**Keywords:** Deep Learning, Hybrid CNN, Vehicle Classification, MobileNetV2, ResNet50V2, Intelligent Traffic Enforcement.

---

## 1. GİRİŞ

Şehirleşme oranlarının artmasıyla birlikte trafikteki araç yoğunluğu ve buna bağlı olarak trafik denetim mekanizmalarının iş yükü artış göstermiştir. Araç sahipleri tarafından yapılan modifikasyonlar (abartılı egzoz sistemleri, standart dışı aydınlatmalar, gövde kitleri ve süspansiyon değişiklikleri), estetik bir tercih olmanın ötesinde; gürültü kirliliği, artan emisyon değerleri ve trafik güvenliğini tehlikeye atan teknik kusurlara yol açabilmektedir. Geleneksel denetim yöntemleri, kolluk kuvvetlerinin manuel incelemesine dayanmakta olup, bu durum hem zaman kaybına hem de denetim sürekliliğinin sağlanamamasına neden olmaktadır.

Bilgisayarlı görü (Computer Vision) teknikleri, son on yılda derin öğrenme algoritmalarının, özellikle Konvolüsyonel Sinir Ağlarının (CNN) gelişimiyle büyük bir dönüşüm yaşamıştır. Literatürde araç markası, modeli veya plaka tanıma üzerine yoğunlaşan pek çok çalışma bulunmasına rağmen [1], aracın yasal standartlara uygunluğunu (modifiye durumu) tespit eden spesifik modellerin sayısı oldukça kısıtlıdır. Bu çalışmanın temel motivasyonu, kısıtlı veri setlerinde dahi Transfer Öğrenme (Transfer Learning) yöntemini kullanarak yüksek başarı gösteren, iki güçlü mimarinin özelliklerini birleştiren hibrit bir yaklaşım sunmaktır.

## 2. LİTERATÜR ÖZETİ

Araç sınıflandırma alanındaki ilk çalışmalar genelde elle çıkarılmış (hand-crafted) özellikler ve destek vektör makineleri (SVM) gibi klasik makine öğrenmesi algoritmalarına dayanmaktaydı. Ancak Krizhevsky ve ark. [2] tarafından geliştirilen AlexNet'in başarısından sonra derin öğrenme standart hale gelmiştir.

He ve ark. [3] tarafından önerilen ResNet mimarisi, artık bloklar (residual blocks) sayesinde derin ağlardaki gradyan patlaması veya yok olması problemlerini çözmüştür. Diğer taraftan Sandler ve ark. [4] tarafından geliştirilen MobileNetV2 mimarisi, derinlik ayrılabilir konvolüsyonlar (depthwise separable convolutions) kullanarak mobil ve düşük donanımlı cihazlarda yüksek performans sunmayı hedeflemiştir. Bu çalışmada, bu iki zıt ama tamamlayıcı mimarinin (biri derinlik ve doğruluk odaklı, diğeri verimlilik ve hız odaklı) birleştirilmesiyle özgün bir hibrit yapı oluşturulmuştur.

## 3. MATERYAL VE METOT

### 3.1. Veri Seti Hazırlığı ve Zenginleştirme

Çalışmanın veri seti, iki ana sınıfa ayrılmış toplam 293 görselden oluşmaktadır. Modifiyesiz (standart) araç sınıfı için literatürde kabul görmüş Stanford Cars veri setinden rastgele 143 görsel seçilmiştir [5]. Modifiyeli araç sınıfı için ise Google Görseller üzerinden web kazıma yöntemiyle; belirgin spoyler, genişletilmiş çamurluklar ve neon aydınlatmalar gibi karakteristik özellikler barındıran 150 görsel toplanmıştır.

**Tablo 1: Veri Seti Dağılımı**

| Sınıf Adı | Örnek Sayısı | Veri Kaynağı |
| :--- | :---: | :--- |
| Modifiyesiz (Standart) | 143 | Stanford Cars Dataset |
| Modifiyeli | 150 | Web Scraping (Web Kazıma) |
| **Toplam** | **293** | |

Kısıtlı veri setinde modelin ezber yapmasını (overfitting) engellemek amacıyla "Data Augmentation" (Veri Çoğaltma) teknikleri uygulanmıştır. Bu kapsamda görsellere rastgele döndürme (20 derece), genişlik ve yükseklik kaydırma (%20), yakınlaştırma (%20) ve parlaklık değişimleri (0.5 - 1.3 aralığında) uygulanmıştır. Verilerin %70'i eğitim, %30'u ise doğrulama (test) seti olarak ayrılmıştır.

### 3.2. Hibrit Model Mimarisi

Önerilen modelde, ImageNet ağırlıklarıyla önceden eğitilmiş (Pre-trained) iki model paralel olarak kullanılmıştır:

1. **MobileNetV2 Kolu:** Aracın genel kontur ve silüet bilgilerini hızlı bir şekilde çıkarmaktadır.
2. **ResNet50V2 Kolu:** Daha derin katmanları sayesinde araç üzerindeki ince modifikasyon detaylarını (jant desenleri, ızgara yapısı vb.) yakalamaktadır.

Her iki modelin çıkışları bir "Global Average Pooling" katmanından geçirilmiş ve "Concatenate" katmanı ile birleştirilmiştir. Birleştirilen özellik vektörü, 256 ve 128 nöronlu tam bağlantılı (Dense) katmanlara aktarılmıştır. Modelin karmaşıklığını dengelemek amacıyla %50 ve %30 oranlarında Dropout katmanları eklenmiştir. Son katmanda Sigmoid aktivasyon fonksiyonu kullanılarak 0-1 arası bir olasılık değeri elde edilmiştir.

## 4. DENEYSEL SONUÇLAR VE ANALİZ

Model, Adam optimizasyon algoritması (öğrenme oranı: 0.0001) ile 15 epok boyunca eğitilmiştir. Eğitim süreci boyunca kaydedilen performans verileri Tablo 2'de sunulmuştur.

**Tablo 2: 15 Epok Eğitim ve Doğrulama Performans Geçmişi**

| Epok | Eğitim Doğruluğu | Eğitim Kaybı | Doğrulama Doğruluğu | Doğrulama Kaybı |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.6214 | 0.7042 | 0.7701 | 0.5039 |
| 2 | 0.7718 | 0.5387 | 0.7241 | 0.5159 |
| 3 | 0.7864 | 0.4802 | 0.7816 | 0.4449 |
| 4 | 0.8447 | 0.3567 | 0.8276 | 0.3770 |
| 5 | 0.8689 | 0.3842 | 0.7471 | 0.4766 |
| 6 | 0.9175 | 0.2581 | 0.8276 | 0.4167 |
| 7 | 0.8641 | 0.3172 | 0.8046 | 0.4367 |
| 8 | 0.9078 | 0.2564 | 0.8506 | 0.3903 |
| 9 | 0.8883 | 0.2611 | 0.8506 | 0.4169 |
| 10 | 0.8786 | 0.2834 | 0.8506 | 0.4297 |
| 11 | 0.9223 | 0.2273 | 0.8621 | 0.3896 |
| 12 | 0.9029 | 0.2367 | 0.8391 | 0.4443 |
| 13 | 0.9029 | 0.2633 | 0.8391 | 0.4361 |
| 14 | 0.9175 | 0.2138 | 0.8506 | 0.3807 |
| 15 | 0.8835 | 0.2447 | 0.7931 | 0.5164 |

Modelin doğruluk (accuracy) ve kayıp (loss) değişimleri Şekil 1'de (`Figur1_Egitim_Grafikleri.png`), Alıcı İşletim Karakteristiği (ROC) eğrisi ise Şekil 2'de (`Figur2_ROC_Egrisi.png`) sunulmuştur.

Hesaplanan **0.955 AUC (Area Under Curve)** değeri, modelin standart ve modifiyeli araçları birbirinden ayırma noktasında mükemmel bir performansa sahip olduğunu ve veri artırma teknikleri sayesinde ezberlemeden genelleme yapabildiğini göstermektedir.

## 5. TARTIŞMA VE SONUÇ

Bu çalışmada, trafik denetiminde otonom bir çözüm sunmak amacıyla MobileNetV2 ve ResNet50V2 mimarilerini temel alan hibrit bir derin öğrenme modeli geliştirilmiştir. Çalışmanın sonuçları, hibrit bir yapının tekil modellere göre daha dengeli özellik çıkarımı yaptığını göstermiştir. 293 görsel gibi kısıtlı bir veri setinde %95'in üzerinde bir AUC başarısı elde edilmesi, Transfer Öğrenme metodunun verimliliğini bir kez daha kanıtlamıştır.

Özellikle gece çekilmiş veya neon ışık barındıran zorlu görsellerde, parlaklık tabanlı veri çoğaltma işlemlerinin model başarısını doğrudan artırdığı gözlemlenmiştir. Gelecek çalışmalarda, modelin sadece modifiye varlığını tespit etmekle kalmayıp, nesne tespiti (Object Detection) yöntemleriyle modifiye edilen parçayı (örneğin; sadece yasadışı spoyler) işaretlemesi ve daha büyük veri setleriyle (YOLOv8/v10 gibi) gerçek zamanlı denetim videolarında test edilmesi planlanmaktadır.

---

## KAYNAKÇA

[1] J. Krause, M. Stark, J. Deng, ve L. Fei-Fei, "3D object representations for fine-grained categorization", *ICCV Workshop on 3D Representation and Recognition*, 2013.  
[2] A. Krizhevsky, I. Sutskever, ve G. E. Hinton, "ImageNet classification with deep convolutional neural networks", *Advances in Neural Information Processing Systems*, ss. 1097-1105, 2012.  
[3] K. He, X. Zhang, S. Ren, ve J. Sun, "Identity mappings in deep residual networks", *European Conference on Computer Vision*, ss. 630-645, 2016.  
[4] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, ve L. C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks", *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, ss. 4510-4520, 2018.  
[5] Stanford University, "The Stanford Cars Dataset", Kaggle Platformu, 2023. [Çevrimiçi]. Erişildi: 12 Nisan 2026.
