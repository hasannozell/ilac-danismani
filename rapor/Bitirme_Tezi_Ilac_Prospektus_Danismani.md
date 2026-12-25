# RESMİ TİTCK PROSPEKTÜSLERİNE DAYALI HİBRİT RAG, FARMAKOLOJİK SINIF KÖPRÜSÜ VE BERTURK TABANLI TÜRKÇE KLİNİK İLAÇ DANIŞMANI SİSTEMİ

**Bitirme Tezi** — Hazırlayan: **Hasan Özel** | Tarih: **Aralık 2026**

---

## ÖZET

Hastaların kullandıkları ilaçların dozajını, yiyecek-içecek ilişkilerini, olası yan etkilerini ve birden fazla ilacın birlikte kullanımından doğabilecek etkileşim risklerini doğru ve anlaşılır biçimde öğrenebilmesi klinik güvenlik açısından kritik bir gereksinimdir. Genel amaçlı Büyük Dil Modelleri (LLM) günlük Türkçe iletişimde yüksek akıcılık sunmakla birlikte, doğrulanmamış bilgi üretme (halüsinasyon) ve güncel Türkiye İlaç ve Tıbbi Cihaz Kurumu (TİTCK) mevzuatına dayanmayan yanıtlar verme riski taşımaktadır.

Bu bitirme tezinde, Türkiye'de ruhsatlı ilaçların resmi TİTCK Kullanma Talimatı (KT) belgelerine dayalı uçtan uca bir Türkçe Klinik İlaç Danışmanı sistemi tasarlanmış, geliştirilmiş ve canlı olarak dağıtılmıştır. TİTCK resmi KÜB/KT veri tablosundan 15.973 satırlık güncel ilaç kataloğu çekilmiş, etken madde bazında tekilleştirilen 1.441 resmi KT PDF belgesi yapısal olarak 6 alt bölüme ayrıştırılarak 42.974 metin parçası hâlinde ChromaDB vektör veritabanına indekslenmiştir. Sistem; Türkçe fonetik yazım hatası toleransı, tuz/hidrat kök etken normalizasyonu, 24 farmakolojik sınıfı kapsayan sınıf köprüsü, soru niyeti yönlendirmeli hibrit erişim (vektör + BM25), çoklu ilaç etkileşim matrisi, yan yana ilaç karşılaştırma ve yeniden eğitilmiş BERTurk v2 klinik risk sınıflandırıcısını bütünleşik bir mimaride birleştirmektedir.

Görülmemiş ilaçlardan oluşan 1.880 örneklik test setinde BERTurk v2 klinik risk sınıflandırıcısı, ilk prototipteki %59,0 Macro-F1 skorunu %99,0 seviyesine (hasta sorusu alt kümesinde %48,3'ten %100,0'e) yükseltmiştir. 40 gerçekçi hasta senaryosundan oluşan uçtan uca değerlendirmede sistem yerel GPU modunda 40/40 (%100,0) başarı, %100,0 Recall@4 ve 0,965 MRR@4 elde etmiş; Streamlit Community Cloud'un 1 GB bellek sınırı için geliştirilen hafif bulut modunda ise 39/40 (%97,5) başarı ve 16,2 ms ortalama arama gecikmesiyle canlıya alınmıştır.

**Anahtar Kelimeler: **Erişim Destekli Üretim (RAG), TİTCK Kullanma Talimatı, BERTurk, Klinik Risk Sınıflandırma, İlaç-İlaç Etkileşimi, Türkçe Doğal Dil İşleme.

## İÇİNDEKİLER

### KISALTMALAR LİSTESİ

**Kısaltmalar Tablosu**

| Kısaltma | Açıklama |
| --- | --- |
| TİTCK | Türkiye İlaç ve Tıbbi Cihaz Kurumu |
| KT | Kullanma Talimatı (Hasta Odaklı Resmi Prospektüs) |
| KÜB | Kısa Ürün Bilgisi (Sağlık Profesyoneli Odaklı Belge) |
| RAG | Retrieval-Augmented Generation (Erişim Destekli Üretim) |
| LLM | Large Language Model (Büyük Dil Modeli) |
| DDI | Drug-Drug Interaction (İlaç-İlaç Etkileşimi) |
| NSAİİ | Steroid Olmayan Antiinflamatuvar İlaçlar |
| PPI | Proton Pompa İnhibitörü (Mide Koruyucu) |
| SSRI / SNRI | Seçici Serotonin / Serotonin-Noradrenalin Geri Alım İnhibitörü |
| BM25 | Best Matching 25 (Olasılıksal Kelime Tabanlı Bilgi Erişim Fonksiyonu) |
| MRR | Mean Reciprocal Rank (Ortalama Ters Sıra) |
| LoRA | Low-Rank Adaptation (Düşük Dereceli Uyarlama) |

## BÖLÜM 1. GİRİŞ

### 1.1 Problemin Tanımı ve Klinik Önemi

Polifarmasi (birden fazla ilacın eş zamanlı kullanımı) ve reçetesiz ağrı kesici, soğuk algınlığı veya mide koruyucu ilaçların yaygın kullanımı, istenmeyen ilaç-ilaç etkileşimleri ve yanlış dozaj kaynaklı önlenebilir klinik risklerin başlıca nedenlerindendir. Türkiye'de hastaların ilaç kullanımı hakkında resmi başvuru kaynağı, Türkiye İlaç ve Tıbbi Cihaz Kurumu (TİTCK) tarafından onaylanan Kullanma Talimatı (KT) belgeleridir. Ancak bu belgeler çoğu zaman 6 ile 15 sayfa arasında değişen yoğun teknik metinler içermekte; hasta örneğin 'Apranax ile Coraspin birlikte içilir mi?' veya 'Hamileliğimin son ayında bu ilacı kullanabilir miyim?' gibi somut bir sorunun yanıtını hızlıca bulmakta zorlanmaktadır.

Son yıllarda yaygınlaşan genel amaçlı Büyük Dil Modelleri (LLM), hastaların sorularını sade bir Türkçeyle yanıtlayabilmektedir; ancak bu modellerin eğitim verileri güncel Türkiye ruhsat belgelerine bağlı değildir. Sonuç olarak modeller, Türkiye'deki yerel ticari marka adlarını yanlış etken maddelerle eşleştirebilmekte, prospektüste yer almayan dozaj veya etkileşim iddiaları üretebilmekte (halüsinasyon) ve yanıtlarının resmi kaynağını doğrulayamamaktadır.

### 1.2 Projenin Amacı ve Kapsamı

Bu çalışmanın temel amacı, yalnızca resmi TİTCK Kullanma Talimatı (KT) metinlerine dayanan, kaynak gösterebilen, Türkçe hasta dilindeki yazım hatalarını ve eşdeğer marka adlarını anlayabilen, çoklu ilaç etkileşimlerini hem etken madde hem de farmakolojik sınıf düzeyinde analiz edebilen ve klinik risk seviyesini otomatik sınıflandırabilen bir web tabanlı İlaç Prospektüs Danışmanı geliştirmektir.

### 1.3 Özgün Katkılar

- **Büyük Ölçekli Resmi Türkçe KT Veri Hattı: **15.973 satırlık TİTCK kataloğu otomatik çekilmiş, 1.441 tekil etken grubu için resmi KT PDF'leri ayrıştırılmış ve %95,4 oranında ayrı etkileşim bölümü çıkarılmıştır.
- **Tuz/Hidrat Normalizasyonu ve Fonetik Yazım Toleransı: **Birebir etken eşleşmesine ek olarak tuz/hidrat farklarını (örn. omeprazol sodyum → omeprazol) ve Türkçe fonetik yazım hatalarını (örn. Apranaks, Agumentin, Korsapin) çözen çok kademeli tespit motoru tasarlanmıştır.
- **24 Farmakolojik Sınıf Köprüsü ve Çoklu Etkileşim Matrisi: **Prospektüslerde tekil marka adı yerine 'NSAİİ', 'beta blokör', 'SSRI' gibi sınıf adlarıyla geçen etkileşimleri yakalayan sınıf sözlüğü ve 2–6 ilaçlık ikili matris analizi geliştirilmiştir.
- **BERTurk v2 Klinik Risk Sınıflandırıcısı: **İlaç bazlı sızıntısız bölünme ile 12.200 eğitim örneği üzerinde yeniden eğitilerek görülmemiş ilaç test setinde Macro-F1 %59,0'dan %99,0'a çıkarılmıştır.
- **Çift Modlu Üretim Mimarisi ve Gemini Tarzı Arayüz: **Yerelde RTX 4070 GPU + ChromaDB + BERTurk v2 + Ollama ile çalışan sistem, bulutta (Streamlit Cloud 1 GB RAM) sıfır-PyTorch bellek-içi BM25 + Gemini/Groq API moduna otomatik geçebilecek şekilde canlıya alınmıştır.

## BÖLÜM 2. LİTERATÜR TARAMASI VE KURAMSAL ÇERÇEVE

### 2.1 Sağlık Alanında Büyük Dil Modelleri ve Halüsinasyon Riski

Dönüştürücü (Transformer) mimarisi (Vaswani vd., 2017) üzerine kurulu Büyük Dil Modelleri, klinik özetleme ve hasta soru-cevap görevlerinde kayda değer başarı göstermiştir. Bununla birlikte tıbbi alan, hata toleransının son derece düşük olduğu yüksek riskli bir uygulamadır. Parametrik belleğe dayalı modeller, yerel ilaç markaları (ör. Türkiye'de yaygın olan Parol, Apranax, Arveles, Coraspin, Beloc) arasında karışıklık yaşayabilmekte ve kaynak göstermeden kesin ifadeler üretebilmektedir.

### 2.2 Erişim Destekli Üretim (RAG) ve Hibrit Arama Yaklaşımları

Lewis vd. (2020) tarafından önerilen Erişim Destekli Üretim (Retrieval-Augmented Generation — RAG), dil modelinin yanıtını harici ve doğrulanabilir bir bilgi tabanından getirilen pasajlara koşullandırarak halüsinasyonu belirgin biçimde azaltır. Yoğun vektör araması (Reimers ve Gurevych, 2019) anlamsal benzerlikte güçlüdür; ancak tıbbi metinlerde etken madde adları, doz birimleri ve 'yiyecek-içecek', 'greyfurt', 'varfarin' gibi kesin terimlerde BM25 benzeri sözcüksel (lexical) eşleştirme ile birleştirilen hibrit arama (Robertson ve Zaragoza, 2009) üst sıralama başarısını (MRR) anlamlı ölçüde artırır.

### 2.3 Türkçe Klinik Doğal Dil İşleme ve BERTurk

Türkçe, sondan eklemeli yapısı ve büyük/küçük 'I/İ/ı/i' harf duyarlılığı nedeniyle standart İngilizce odaklı NLP boru hatlarında özel ön işleme gerektirir. Schweter (2020) tarafından 35 GB Türkçe derlem üzerinde önceden eğitilmiş BERTurk (`dbmdz/bert-base-turkish-cased`), Türkçe metin sınıflandırma görevlerinde güçlü bir temel oluşturmaktadır. Bu çalışmada BERTurk, klinik risk kategorizasyonu (Bilgi/Kullanım, Genel Yan Etki, Yüksek Risk/Acil, İlaç Etkileşimi) için alan-özgü verilerle ince ayarlanmıştır.

### 2.4 İlaç-İlaç Etkileşim Sistemleri ve Resmi TİTCK Belgeleri

TİTCK, ruhsatlı her beşeri tıbbi ürün için sağlık profesyonellerine yönelik Kısa Ürün Bilgisi (KÜB) ve hastalara yönelik sadeleştirilmiş Kullanma Talimatı (KT) yayınlamaktadır. Standart bir KT belgesi 5 ana bölümden oluşur: (1) Nedir ve ne için kullanılır, (2) Kullanmadan önce dikkat edilmesi gerekenler (alt başlık olarak 'Diğer ilaçlar ile birlikte kullanımı' içerir), (3) Nasıl kullanılır, (4) Olası yan etkiler ve (5) Saklanması. Bu çalışmada yalnızca hasta dostu KT belgeleri hedeflenmiş, KÜB belgeleri otomatik olarak filtrelenmiştir.

## BÖLÜM 3. VERİ SETİ OLUŞTURMA VE ÖN İŞLEME

### 3.1 TİTCK Resmi KÜB/KT Kataloğunun Çekilmesi

Veri toplama aşamasında TİTCK'nın resmi KÜB/KT sorgulama arayüzünün (`/kubkt`) arka planda kullandığı DataTables uç noktası (`/getkubktviewdatatable`) CSRF oturum belirteciyle incelenmiştir (`scripts/fetch_titck_kt.py`). Sayfalı isteklerle toplam 15.973 ruhsatlı ilaç satırından oluşan güncel katalog (`data/titck_catalog.json`) oluşturulmuştur. Her kayıt; kısa marka adı, tam ürün adı, etken madde, firma, KT onay tarihi ve resmi PDF bağlantısını içermektedir.

### 3.2 Etken Madde Bazlı Tekilleştirme ve PDF Doğrulama

Aynı etken maddenin onlarca jenerik ve doz varyantını tekrar tekrar indirmek yerine katalog, normalize edilmiş etken madde anahtarına (`etken_key`) göre tekilleştirilmiş; hastane/aşı/parenteral ürünler dışlanarak günlük ayaktan tedavide yaygın kullanılan 1.443 benzersiz etken grubu için en güncel oral/standart KT PDF'leri indirilmiştir. İndirilen her PDF, PyMuPDF (`pymupdf`) ile açılıp metin okunabilirliği doğrulanmıştır. İşleme aşamasında KÜB formatında olduğu tespit edilen 2 dosya (`Kovipir` ve OCR'lı KÜB olan `Sibaris`) elenmiş, toplam **1.441 temiz KT belgesi** veritabanına dahil edilmiştir.

### 3.3 Yapısal Bölüm Ayrıştırma ve Türkçe Karakter Normalizasyonu

İlk ayrıştırma analizinde iki kritik veri kalitesi problemi tespit edilip çözülmüştür: (i) TİTCK tablolarındaki büyük harfli Latin/İngilizce marka ve etken adlarının (`LYRICA`, `AUGMENTIN`, `IBUPROFEN`) Türkçe küçük harfe çevrilirken `I → ı` dönüşümüne uğraması sonucu 450 ilaç adında ve 726 etken maddede bozuk noktasız `ı` oluştuğu görülmüştür (`Lyrıca`, `Augmentın`, `ıbuprofen`). Gerçek Türkçe kelimeleri (`balık yağı`, `sarmaşığı`, `arıtılmış`, `aşı` vb.) koruyan akıllı yazım düzeltici (`ilac_yazi_duzelt`) ile bozuk ilaç adı sayısı 450'den 0'a indirilmiştir. (ii) İçindekiler (TOC) bölgesine geri düşme, başlık içi satır sonları ve 'dikkat etmeniz gerekenler' / 'niçin kullanılır' / 'Diğer ilaçlarla ile birlikte kullanımı' gibi resmi PDF varyasyonları için düzenli ifadeler genişletilmiş; böylece ayrı `ilac_etkilesimleri` bölümü çıkarılan ilaç oranı %94,2'den **%95,4'e (1.375 / 1.441)** yükselmiştir.

**Tablo 1. Oluşturulan TİTCK Prospektüs Veri Kümesi İstatistikleri**

| Özellik | Değer |
| --- | --- |
| TİTCK Resmi Katalog Satır Sayısı | 15,973 |
| İşlenen Temiz Resmi KT (PDF) Sayısı | 1,441 |
| ChromaDB Toplam İndekslenen Parça (Chunk) | 42,974 |
| Ayrı 'İlaç Etkileşimleri' Bölümü Olan KT | 1,375 / 1,441 (%95.4) |
| Farmakolojik Sınıfa Atanan İlaç Sayısı (24 Sınıf) | 509 |
| Katalog Birebir Etken Kapsamı | 10,685 satır (%66,9) |
| Tuz/Hidrat Normalizasyonu ile Ek Kapsam | +194 satır (Toplam %68.1) |
| Bulut Dağıtım Sıkıştırılmış Veri Boyutu (.json.gz) | 6,78 MB (Ham JSON: 26,98 MB) |

![Şekil 1. 1.441 TİTCK KT içindeki en yaygın 12 farmakolojik sınıf (sol) ve 15.973 satırlık katalog kapsamı (sağ).](gorseller/sekil_02_veri_seti_dagilimi.png)
*Şekil 1. 1.441 TİTCK KT içindeki en yaygın 12 farmakolojik sınıf (sol) ve 15.973 satırlık katalog kapsamı (sağ).*

## BÖLÜM 4. SİSTEM MİMARİSİ VE YÖNTEM

### 4.1 Uçtan Uca Sistem Mimarisi

Sistem, modüler ve bakım kolaylığı yüksek iki ana katman üzerine kurulmuştur: saf klinik NLP, erişim, etkileşim ve risk motorunu barındıran `app/clinical_nlp.py` çekirdeği ile Gemini esinli kullanıcı arayüzünü ve çoklu LLM bağlantılarını yöneten `app/app.py` sunum katmanı. Uçtan uca veri akışı Şekil 2'de gösterilmektedir.

![Şekil 2. İlaç Prospektüs Danışmanı uçtan uca Hibrit RAG, farmakolojik sınıf köprüsü ve klinik risk analizi mimarisi.](gorseller/sekil_01_sistem_mimarisi.png)
*Şekil 2. İlaç Prospektüs Danışmanı uçtan uca Hibrit RAG, farmakolojik sınıf köprüsü ve klinik risk analizi mimarisi.*

### 4.2 Çok Kademeli İlaç Tespit ve Türkçe Fonetik Bulanık Eşleştirme

Kullanıcının doğal Türkçe sorusundan ilaç adlarını yüksek kesinlikle çıkarabilmek için 5 aşamalı bir boru hattı tasarlanmıştır: (1) Türkçe çekim eki soyma (`Parol'u`, `Apranax'ın`, `Augmentinle` → kök adaylar) sonrası doğrudan KT veritabanı marka eşleşmesi, (2) tek etken maddeli ilaçlar için etken madde eşleşmesi (`ibuprofen → Nurofen`), (3) 15.973 satırlık TİTCK kataloğu üzerinden birebir etken (`Minoset → Parol`) veya tuz/hidrat kök etken eşleşmesi (`Omizol [omeprazol sodyum] → Prosek [omeprazol]`), (4) güncel katalogdan çıkmış ancak halk arasında sık sorulan tarihi marka köprüsü (`Coumadin → Warfmadin [varfarin sodyum]`) ve (5) Türkçe fonetik dönüşüm (`c↔k`, `x↔ks`, `ph↔f`, `y↔i`) destekli yüksek eşikli (`>= 0,82`) bulanık eşleştirme (`Apranaks → Apranax`, `Agumentin → Augmentin`, `Korsapin → Coraspin`, `Ventolyn → Ventolin`).

### 4.3 24 Farmakolojik Sınıf Köprüsü ve Çoklu Etkileşim Matrisi

Resmi prospektüsler etkileşim uyarılarında her ticari markayı tek tek sıralamak yerine çoğu zaman farmakolojik grup adlarını kullanır (ör. Apranax KT'si 'beta blokörlerin etkisini azaltabilir' veya 'SSRI grubu ilaçlarla kanama riski artar' der ancak 'Beloc' veya 'Cipralex' yazmaz). Bu boşluğu kapatmak amacıyla 24 temel farmakolojik sınıf (NSAİİ, Antiagregan, Antikoagülan, Beta Blokör, ACE İnhibitörü, ARB, Diüretik, SSRI/SNRI, Kortikosteroid, PPI, Statin, Kinolon, Makrolid, Opioid, Benzodiazepin vb.) ve klinik açıdan kritik sınıf çifti kuralları tanımlanmıştır. Çoklu etkileşim analiz motoru (`coklu_etkilesim_analiz`), kullanıcının seçtiği 2 ile 6 ilaç arasındaki tüm ikili kombinasyonları sınıf kuralları ve resmi KT etkileşim pasajlarıyla birleştirerek 'Yüksek Risk', 'Dikkat' veya 'Belirgin Uyarı Yok' şeklinde sınıflandırmaktadır.

### 4.4 Soru Niyeti Yönlendirmeli Hibrit RAG ve Sorgu Genişletme

Tekil embedding aramasında hastaların günlük ifadeleri ('aç mı tok mu', 'günde en fazla kaç tane') ile resmi prospektüs başlıkları ('yiyecek ve içecek ile kullanılması', 'uygun kullanım ve doz/uygulama sıklığı') arasında sözcüksel kopukluk yaşanabilmektedir. Bu sorunu gidermek için: (i) `sorgu_genislet()` fonksiyonu hasta sorgusunu resmi KT eşanlamlılarıyla zenginleştirir, (ii) `soru_bolum_niyeti()` soruyu hedef KT bölümüne yönlendirir ve (iii) nihai sıralama skoru yoğun vektör kosinüs benzerliği + BM25 benzeri kelime örtüşmesi + bölüm/sınıf bonusu bileşimiyle hesaplanır. Böylece örneğin 'Parol aç mı tok mu?' sorusunda 'PAROL'un yiyecek ve içecek ile kullanılması' pasajı doğrudan 1. sırada getirilmektedir.

### 4.5 BERTurk v2 Klinik Risk Sınıflandırıcısı ve Acil Kırmızı Bayrak Katmanı

İlk prototipte yalnızca 13 ilacın 1.301 prospektüs cümlesiyle eğitilmiş BERTurk v1 modeli, hasta sorularında düşük genelleme göstermiş ve 'Lyrica ne için kullanılır?' gibi masum bilgi sorularında dahi yanlış yüksek risk alarmları üretmiştir. Bu çalışmada `scripts/train_berturk_v2.py` ile 1.441 resmi KT belgesinden ilaç bazlı sızıntısız bölünme (%80 eğitim, %10 doğrulama, %10 test ilaçları) uygulanarak 4 sınıfta tam dengeli **12.200 eğitim, 1.880 doğrulama ve 1.880 test** örneği oluşturulmuştur. Veri setine hem prospektüs cümleleri hem de gerçekçi hasta soru kalıpları dahil edilmiş; `dbmdz/bert-base-turkish-cased` modeli RTX 4070 GPU üzerinde FP16 karma hassasiyetle 3 epoch (batch=32, lr=2.5e-5, label smoothing=0.05, cosine schedule) ince ayarlanmıştır. Üretim ortamında BERTurk v2 çıktısı, acil kırmızı bayrak belirtilerini (`yüz/boğaz şişmesi`, `nefes alamama`, `siyah dışkı / mide kanaması`, `bayılma`) ve yalnızca gebelik/emzirme cümlelerine odaklanan paragraf-tabanlı güvenlik kuralını içeren hibrit bir katmanla desteklenmiştir.

### 4.6 Çift Modlu Dağıtım: Yerel GPU ve Streamlit Cloud Hafif Mod

Proje hem yerel geliştirme ortamında (RTX 4070 + ChromaDB + BERTurk v2 + Ollama / Qwen2.5 LoRA) hem de ücretsiz bulut ortamında (Streamlit Community Cloud, 1 GB RAM sınırı) kesintisiz çalışacak şekilde tasarlanmıştır. Bulutta `chromadb` ve `torch` paketleri yüklenmeden `ClinicalRAGEngine` otomatik olarak sıkıştırılmış `prospektusler.json.gz` (6,78 MB) üzerinde bellek-içi BM25 + bölüm niyeti + farmakolojik sınıf motoruna geçmekte; yanıt üretimi için de sıfır ek bağımlılıkla çalışan Google Gemini API ve Groq API (Llama-3.3-70B) REST istemcilerini kullanmaktadır.

## BÖLÜM 5. UYGULAMA ARAYÜZÜ VE CANLI EKRAN GÖRÜNTÜLERİ

Kullanıcı arayüzü, hastaların teknik karmaşıklık yaşamadan doğal bir sohbet deneyimi elde edebilmesi için modern Gemini tasarım dilinden esinlenerek Koyu Mod ve Parlak Mod destekli olarak geliştirilmiştir. Sol menüde yeni sohbet, kalıcı sohbet geçmişi, isteğe bağlı Hasta Profili filtreleri (Hamilelik, Emzirme, Mide Hassasiyeti, Böbrek/Karaciğer, Kan Sulandırıcı), tema geçişi ve gizli ayarlar yer almaktadır. Aşağıda canlı uygulamadan alınmış 5 temel ekran görüntüsü sunulmaktadır.

![Şekil 3. İlaç Danışmanı Gemini tarzı Koyu Mod karşılama ekranı, sol gezinme paneli ve hızlı örnek soru çipleri.](gorseller/ekran_01_ana_ekran_koyu.png)
*Şekil 3. İlaç Danışmanı Gemini tarzı Koyu Mod karşılama ekranı, sol gezinme paneli ve hızlı örnek soru çipleri.*

![Şekil 4. 'Apranax ile Coraspin birlikte içilir mi?' sorgusunda ikili etkileşim yanıtı, klinik risk rozeti, resmi TİTCK KT kaynakları ve akıllı takip sorusu çipleri.](gorseller/ekran_02_sohbet_etkilesim.png)
*Şekil 4. 'Apranax ile Coraspin birlikte içilir mi?' sorgusunda ikili etkileşim yanıtı, klinik risk rozeti, resmi TİTCK KT kaynakları ve akıllı takip sorusu çipleri.*

![Şekil 5. Yan Yana İlaç Karşılaştırma ekranı (Apranax vs Arveles): otomatik çift NSAİİ yüksek risk uyarısı ve bölümlere ayrılmış prospektüs kartları.](gorseller/ekran_03_ilac_karsilastirma.png)
*Şekil 5. Yan Yana İlaç Karşılaştırma ekranı (Apranax vs Arveles): otomatik çift NSAİİ yüksek risk uyarısı ve bölümlere ayrılmış prospektüs kartları.*

![Şekil 6. Çoklu İlaç Etkileşim Kontrolü ekranı (Apranax + Coraspin + Beloc Zok): tüm ikili çiftler için risk seviyesi özeti ve sınıf bazlı uyarı kartları.](gorseller/ekran_04_coklu_etkilesim_matrisi.png)
*Şekil 6. Çoklu İlaç Etkileşim Kontrolü ekranı (Apranax + Coraspin + Beloc Zok): tüm ikili çiftler için risk seviyesi özeti ve sınıf bazlı uyarı kartları.*

![Şekil 7. Parlak Mod görünümünde İlaç Rehberi ve Muadil Listesi ekranı (Parol için TİTCK kataloğundaki 73 birebir muadil marka ve resmi KT bağlantıları).](gorseller/ekran_05_ilac_rehberi_parlak.png)
*Şekil 7. Parlak Mod görünümünde İlaç Rehberi ve Muadil Listesi ekranı (Parol için TİTCK kataloğundaki 73 birebir muadil marka ve resmi KT bağlantıları).*

## BÖLÜM 6. DENEYSEL SONUÇLAR VE DEĞERLENDİRME

### 6.1 BERTurk v1 vs v2 Karşılaştırması ve Karmaşıklık Matrisi

Aynı 1.880 örneklik (eğitimde hiç görülmemiş ilaçlardan oluşan) test seti üzerinde BERTurk v1 ve BERTurk v2 modellerinin karşılaştırmalı sonuçları Tablo 2 ve Şekil 8'de sunulmuştur. Veri ölçeğinin 13 ilaçtan 1.441 KT'ye çıkarılması ve hasta sorusu kalıplarının dengeli biçimde eklenmesiyle genel doğruluk %58,5'ten **%99,0'a**, hasta sorusu Macro-F1 skoru ise %48,3'ten **%100,0'e** yükselmiştir.

**Tablo 2. BERTurk v1 ve v2 Modellerinin Görülmemiş İlaç Test Seti (N=1.880) Performans Karşılaştırması**

| Metrik | BERTurk v1 (13 İlaç / 1.301 Cümle) | BERTurk v2 (1.441 KT / 12.200 Örnek) | İyileşme |
| --- | --- | --- | --- |
| Genel Doğruluk (Accuracy) | %58.5 | %99.0 | +40.6 puan |
| Genel Macro-F1 | %59.0 | %99.0 | +40.0 puan |
| Prospektüs Alt Kümesi F1 (N=1.400) | %61.8 | %98.7 | +36.9 puan |
| Hasta Sorusu Alt Kümesi F1 (N=480) | %48.3 | %100.0 | +51.7 puan |
| Sınıf F1 — BILGI_KULLANIM | %51.5 | %99.4 | +47.9 puan |
| Sınıf F1 — YAN_ETKI_GENEL | %69.7 | %98.7 | +29.0 puan |
| Sınıf F1 — YUKSEK_RISK_ACIL | %54.8 | %98.7 | +43.9 puan |
| Sınıf F1 — ILAC_ETKILESIMI | %60.2 | %99.4 | +39.2 puan |

![Şekil 8. BERTurk v1 ve v2 klinik risk sınıflandırıcılarının test seti başarı karşılaştırması.](gorseller/sekil_03_berturk_v1_vs_v2.png)
*Şekil 8. BERTurk v1 ve v2 klinik risk sınıflandırıcılarının test seti başarı karşılaştırması.*

![Şekil 9. Görülmemiş 1.880 test örneği üzerinde BERTurk v1 (sol) ve BERTurk v2 (sağ) karmaşıklık matrisleri.](gorseller/sekil_04_berturk_confusion_matrix.png)
*Şekil 9. Görülmemiş 1.880 test örneği üzerinde BERTurk v1 (sol) ve BERTurk v2 (sağ) karmaşıklık matrisleri.*

### 6.2 40 Senaryoluk Uçtan Uca Değerlendirme ve Bilgi Erişim Metrikleri

Sistemin gerçek hasta kullanımı sırasındaki doğruluğunu ölçmek için 8 farklı kategoride 40 senaryoluk otomatik değerlendirme paketi (`scripts/evaluate_system.py`) geliştirilmiştir. Testler; tek ilaç kullanımı, katalog eşdeğer çözümleme, tuz eşdeğeri, Türkçe yazım hatası toleransı, ikili etkileşim, çoklu etkileşim matrisi, acil klinik risk / yanlış alarm koruması (ör. Parol gebelikte yanlış kırmızı alarm vermemeli, Apranax vermeli) ve çok turlu bağlam izolasyonunu kapsamaktadır.

**Tablo 3. 40 Senaryoluk Uçtan Uca Değerlendirme Sonuçları (Yerel GPU Tam Mod vs Bulut Hafif Mod)**

| Kategori / Metrik | Senaryo Sayısı | Yerel GPU Modu (ChromaDB + BERTurk v2) | Bulut Hafif Mod (BM25 + Kural) |
| --- | --- | --- | --- |
| Tek İlaç Kullanım / Dozaj / Yan Etki | 6 | 6 / 6 (%100,0) | 6 / 6 (%100,0) |
| Katalog Eşdeğer Marka Çözümleme | 3 | 3 / 3 (%100,0) | 3 / 3 (%100,0) |
| Tuz/Hidrat Kök Etken Eşleştirme | 3 | 3 / 3 (%100,0) | 2 / 3 (%66,7) |
| Türkçe Fonetik Yazım Hatası Toleransı | 4 | 4 / 4 (%100,0) | 4 / 4 (%100,0) |
| İkili İlaç & Sınıf Köprülü Etkileşim | 8 | 8 / 8 (%100,0) | 8 / 8 (%100,0) |
| Klinik Risk, Acil Bayrak & Hasta Profili | 8 | 8 / 8 (%100,0) | 8 / 8 (%100,0) |
| Uydurma İlaç Güvenliği & Bağlam İzolasyonu | 5 | 5 / 5 (%100,0) | 5 / 5 (%100,0) |
| Çoklu İlaç Etkileşim Matrisi (3 İlaçlı) | 3 | 3 / 3 (%100,0) | 3 / 3 (%100,0) |
| TOPLAM GENEL SKOR | 40 | 40 / 40 (%100,0) | 39 / 40 (%97,5) |
| Retrieval Recall@4 | 33 | %100.0 (33/33) | %97,0 (32/33) |
| Retrieval MRR@4 | 33 | 0.965 | 0,864 |
| Ortalama Sorgu Gecikmesi | 37 | 105.1 ms | 16,2 ms |

![Şekil 10. 40 senaryoluk kategori başarı dağılımı (sol) ve Yerel GPU vs Bulut Hafif Mod karşılaştırması (sağ).](gorseller/sekil_05_sistem_degerlendirme.png)
*Şekil 10. 40 senaryoluk kategori başarı dağılımı (sol) ve Yerel GPU vs Bulut Hafif Mod karşılaştırması (sağ).*

### 6.3 Kısıtlar ve Hata Analizi

Sistemin bilinen üç temel kısıtı bulunmaktadır: (1) İndirilen 1.441 KT belgesi ayaktan tedavide sık kullanılan etken gruplarının büyük çoğunluğunu (katalogda %68,1) kapsamakla birlikte, hastane içi kemoterapi, aşı ve nadir parenteral ilaçlar kapsam dışındadır; veritabanında olmayan bir ilaç sorulduğunda sistem halüsinasyon yapmak yerine açıkça kayıt bulunmadığını bildirir. (2) 1.441 PDF'in %4,6'sında (66 belge) eski taranmış OCR kalitesi nedeniyle ayrı etkileşim alt başlığı tespit edilememiş, bu belgelerde tüm metin üzerinden arama yapılmıştır. (3) Üretilen yanıtlar tıbbi tanı veya reçete yerine geçmez; sistem yalnızca resmi TİTCK prospektüs bilgisine erişimi kolaylaştırır.

## BÖLÜM 7. SONUÇ VE GELECEK ÇALIŞMALAR

Bu bitirme tezinde, Türkiye'deki hastaların ilaç kullanma talimatlarına doğal, hızlı ve güvenli biçimde erişebilmesi için resmi TİTCK verilerine dayanan uçtan uca bir klinik yapay zeka danışmanı geliştirilmiştir. Veri toplama, temizleme, vektör indeksleme, farmakolojik sınıf köprüsü, BERTurk v2 risk sınıflandırması, çoklu etkileşim matrisi, yan yana karşılaştırma ve bulut dağıtım aşamalarının tamamı nicel değerlendirme metrikleriyle doğrulanmıştır.

Gelecek çalışmalarda sistemin şu yönlerde genişletilmesi planlanmaktadır:

- **Görsel Reçete / İlaç Kutusu Tanıma (OCR): **Hastaların ilaç kutusu fotoğrafını yükleyerek tek tıkla çoklu etkileşim matrisine aktarabilmesi.
- **Klinik Uzman Doğrulaması: **Eczacı ve hekimlerden oluşan bir değerlendirme paneliyle LLM yanıtlarının klinik doğruluk ve anlaşılabilirlik skorlarının (Likert ölçeği) ölçülmesi.
- **Otomatik Periyodik TİTCK Senkronizasyonu: **GitHub Actions ile haftalık olarak TİTCK güncellemelerinin izlenip yeni onaylanan KT belgelerinin otomatik eklenmesi.
- **Otomatik Kaynak Sadakati (Faithfulness) Denetimi: **LLM çıktısındaki her iddianın getirilen KT cümleleriyle NLI (Natural Language Inference) modeli üzerinden otomatik doğrulanması.

## KAYNAKÇA

- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. International Conference on Learning Representations (ICLR).
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. Advances in Neural Information Processing Systems (NeurIPS), 33, 9459–9474.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP), 3982–3992.
- Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389.
- Schweter, S. (2020). BERTurk — BERT models for Turkish. Zenodo. https://doi.org/10.5281/zenodo.3770924
- TİTCK — Türkiye İlaç ve Tıbbi Cihaz Kurumu. (2026). Resmi Kısa Ürün Bilgisi (KÜB) ve Kullanma Talimatı (KT) Veritabanı. T.C. Sağlık Bakanlığı. https://www.titck.gov.tr/kubkt
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems (NeurIPS), 30.

## EK A. PROJE KAYNAK KODU VE GITHUB ERİŞİMİ

Bu bitirme tezi kapsamında geliştirilen tüm kaynak kodları, TİTCK veri toplama ve ayrıştırma betikleri, BERTurk v2 eğitim kodu, 40 senaryoluk otomatik değerlendirme paketi, sıkıştırılmış 1.441 KT veri kümesi ve Streamlit Cloud dağıtım yapılandırması açık kaynak olarak aşağıdaki GitHub deposunda paylaşılmıştır:

**GitHub Deposu:** [https://github.com/hasanozell/ilac-danismani](https://github.com/hasanozell/ilac-danismani)
