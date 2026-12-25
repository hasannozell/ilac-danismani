"""Bitirme Tezi formatında Word (.docx) ve Markdown (.md) rapor üreticisi.

Tüm bilimsel grafikleri (300 DPI) ve canlı uygulama ekran görüntülerini (1440x900)
gömülü olarak içeren akademik tez belgesini rapor/ klasörüne üretir.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent.parent
RAPOR_DIR = BASE_DIR / "rapor"
IMG_DIR = RAPOR_DIR / "gorseller"
RAPOR_DIR.mkdir(parents=True, exist_ok=True)

DOCX_OUT = RAPOR_DIR / "Bitirme_Tezi_Ilac_Prospektus_Danismani.docx"
MD_OUT = RAPOR_DIR / "Bitirme_Tezi_Ilac_Prospektus_Danismani.md"
GITHUB_URL = "https://github.com/hasanozell/ilac-danismani"

BERT_METRICS = json.loads((BASE_DIR / "data" / "berturk_eval_metrics.json").read_text(encoding="utf-8"))
EVAL_REPORT = json.loads((BASE_DIR / "data" / "eval_report.json").read_text(encoding="utf-8"))


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)


def add_hyperlink(paragraph, text: str, url: str) -> None:
    part = paragraph.part
    r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rStyle = OxmlElement("w:rStyle")
    rStyle.set(qn("w:val"), "Hyperlink")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1D4ED8")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(color)
    rPr.append(u)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


class ThesisBuilder:
    def __init__(self) -> None:
        self.doc = Document()
        self.md_lines: list[str] = []
        self._configure_styles()

    def _configure_styles(self) -> None:
        for sec in self.doc.sections:
            sec.top_margin = Cm(2.5)
            sec.bottom_margin = Cm(2.5)
            sec.left_margin = Cm(3.0)
            sec.right_margin = Cm(2.5)
            add_page_number_footer(sec)

        normal = self.doc.styles["Normal"]
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(12)
        normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        normal.paragraph_format.line_spacing = 1.5
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def cover_page(self) -> None:
        def center_p(text: str, size: int, bold: bool = False, space_before: int = 0, space_after: int = 6, color=(0x0F, 0x17, 0x2A)):
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(space_before)
            p.paragraph_format.space_after = Pt(space_after)
            p.paragraph_format.line_spacing = 1.25
            r = p.add_run(text)
            r.font.name = "Times New Roman"
            r.font.size = Pt(size)
            r.bold = bold
            r.font.color.rgb = RGBColor(*color)

        center_p("T.C.", 14, bold=True, space_before=12)
        center_p("[ÜNİVERSİTE ADI]", 14, bold=True)
        center_p("[MÜHENDİSLİK FAKÜLTESİ / BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ]", 12, bold=True, space_after=48)

        center_p("BİTİRME TEZİ", 13, bold=True, color=(0x1D, 0x4E, 0xD8), space_after=18)
        center_p(
            "RESMİ TİTCK PROSPEKTÜSLERİNE DAYALI HİBRİT RAG,\n"
            "FARMAKOLOJİK SINIF KÖPRÜSÜ VE BERTURK TABANLI\n"
            "TÜRKÇE KLİNİK İLAÇ DANIŞMANI SİSTEMİ",
            16,
            bold=True,
            space_after=48,
        )

        center_p("Hazırlayan", 11, bold=False, color=(0x47, 0x55, 0x69), space_after=2)
        center_p("Hasan ÖZEL", 14, bold=True, space_after=28)

        center_p("Tez Danışmanı", 11, bold=False, color=(0x47, 0x55, 0x69), space_after=2)
        center_p("[Unvan Ad Soyad]", 13, bold=True, space_after=56)

        center_p("ARALIK 2026", 12, bold=True)
        self.doc.add_page_break()

        self.md_lines.extend([
            "# RESMİ TİTCK PROSPEKTÜSLERİNE DAYALI HİBRİT RAG, FARMAKOLOJİK SINIF KÖPRÜSÜ VE BERTURK TABANLI TÜRKÇE KLİNİK İLAÇ DANIŞMANI SİSTEMİ",
            "",
            "**Bitirme Tezi** — Hazırlayan: **Hasan Özel** | Tarih: **Aralık 2026**",
            "",
            "---",
            "",
        ])

    def h1(self, title: str, page_break: bool = True) -> None:
        if page_break:
            self.doc.add_page_break()
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(10)
        p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(15)
        r.bold = True
        r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        self.md_lines.extend([f"## {title}", ""])

    def h2(self, title: str) -> None:
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.keep_with_next = True
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)
        r.bold = True
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        self.md_lines.extend([f"### {title}", ""])

    def _add_formatted_runs(self, para, text: str, font_size: float = 12.0) -> None:
        """Metindeki **kalın** ve `kod` parçalarını Word biçimlendirmesine çevirir."""
        token_re = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
        for part in token_re.split(text):
            if not part:
                continue
            if part.startswith("**") and part.endswith("**"):
                r = para.add_run(part[2:-2])
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size)
            elif part.startswith("`") and part.endswith("`"):
                r = para.add_run(part[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(max(9.5, font_size - 1.5))
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            else:
                r = para.add_run(part)
                r.font.name = "Times New Roman"
                r.font.size = Pt(font_size)

    def p(self, text: str, bold_prefix: str = "") -> None:
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.line_spacing = 1.5
        para.paragraph_format.space_after = Pt(6)
        if bold_prefix:
            rb = para.add_run(bold_prefix)
            rb.bold = True
            rb.font.name = "Times New Roman"
            rb.font.size = Pt(12)
        self._add_formatted_runs(para, text, font_size=12.0)
        md_txt = f"**{bold_prefix}**{text}" if bold_prefix else text
        self.md_lines.extend([md_txt, ""])

    def bullet(self, lead: str, text: str) -> None:
        para = self.doc.add_paragraph(style="List Bullet")
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.line_spacing = 1.35
        para.paragraph_format.space_after = Pt(3)
        r1 = para.add_run(lead)
        r1.bold = True
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11.5)
        self._add_formatted_runs(para, text, font_size=11.5)
        self.md_lines.append(f"- **{lead}**{text}")

    def end_bullets(self) -> None:
        self.md_lines.append("")

    def table(self, caption: str, headers: list[str], rows: list[list[str]]) -> None:
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cap.paragraph_format.space_before = Pt(8)
        cap.paragraph_format.space_after = Pt(4)
        cap.paragraph_format.keep_with_next = True
        rc = cap.add_run(caption)
        rc.bold = True
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(10.5)
        rc.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)

        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.style = "Table Grid"

        hdr_cells = tbl.rows[0].cells
        for i, h in enumerate(headers):
            set_cell_shading(hdr_cells[i], "1E3A8A")
            p = hdr_cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(h)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(10)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for r_idx, row in enumerate(rows):
            cells = tbl.rows[r_idx + 1].cells
            bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
            for c_idx, val in enumerate(row):
                set_cell_shading(cells[c_idx], bg)
                p = cells[c_idx].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(2)
                r = p.add_run(str(val))
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(6)

        self.md_lines.append(f"**{caption}**")
        self.md_lines.append("")
        self.md_lines.append("| " + " | ".join(headers) + " |")
        self.md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            self.md_lines.append("| " + " | ".join(str(x) for x in row) + " |")
        self.md_lines.append("")

    def figure(self, img_filename: str, caption: str, width_inches: float = 5.9) -> None:
        img_path = IMG_DIR / img_filename
        if not img_path.exists():
            self.p(f"[Görsel bulunamadı: {img_filename}]")
            return
        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

        p_cap = self.doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(10)
        r = p_cap.add_run(caption)
        r.italic = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

        self.md_lines.extend([f"![{caption}](gorseller/{img_filename})", f"*{caption}*", ""])

    def build(self) -> None:
        dq = EVAL_REPORT["data_quality"]
        v1 = BERT_METRICS["v1_test"]
        v2 = BERT_METRICS["v2_test"]
        ir = EVAL_REPORT["ir_metrics"]

        # 0. KAPAK
        self.cover_page()

        # ÖZET
        self.h1("ÖZET", page_break=False)
        self.p(
            "Hastaların kullandıkları ilaçların dozajını, yiyecek-içecek ilişkilerini, olası yan etkilerini ve birden fazla ilacın "
            "birlikte kullanımından doğabilecek etkileşim risklerini doğru ve anlaşılır biçimde öğrenebilmesi klinik güvenlik açısından "
            "kritik bir gereksinimdir. Genel amaçlı Büyük Dil Modelleri (LLM) günlük Türkçe iletişimde yüksek akıcılık sunmakla birlikte, "
            "doğrulanmamış bilgi üretme (halüsinasyon) ve güncel Türkiye İlaç ve Tıbbi Cihaz Kurumu (TİTCK) mevzuatına dayanmayan yanıtlar "
            "verme riski taşımaktadır."
        )
        self.p(
            "Bu bitirme tezinde, Türkiye'de ruhsatlı ilaçların resmi TİTCK Kullanma Talimatı (KT) belgelerine dayalı uçtan uca bir "
            "Türkçe Klinik İlaç Danışmanı sistemi tasarlanmış, geliştirilmiş ve canlı olarak dağıtılmıştır. TİTCK resmi KÜB/KT veri "
            "tablosundan 15.973 satırlık güncel ilaç kataloğu çekilmiş, etken madde bazında tekilleştirilen 1.441 resmi KT PDF belgesi "
            "yapısal olarak 6 alt bölüme ayrıştırılarak 42.974 metin parçası hâlinde ChromaDB vektör veritabanına indekslenmiştir. "
            "Sistem; Türkçe fonetik yazım hatası toleransı, tuz/hidrat kök etken normalizasyonu, 24 farmakolojik sınıfı kapsayan sınıf "
            "köprüsü, soru niyeti yönlendirmeli hibrit erişim (vektör + BM25), çoklu ilaç etkileşim matrisi, yan yana ilaç karşılaştırma "
            "ve yeniden eğitilmiş BERTurk v2 klinik risk sınıflandırıcısını bütünleşik bir mimaride birleştirmektedir."
        )
        self.p(
            f"Görülmemiş ilaçlardan oluşan 1.880 örneklik test setinde BERTurk v2 klinik risk sınıflandırıcısı, ilk prototipteki "
            f"%59,0 Macro-F1 skorunu %99,0 seviyesine (hasta sorusu alt kümesinde %48,3'ten %100,0'e) yükseltmiştir. 40 gerçekçi "
            f"hasta senaryosundan oluşan uçtan uca değerlendirmede sistem yerel GPU modunda 40/40 (%100,0) başarı, %100,0 Recall@4 ve "
            f"0,965 MRR@4 elde etmiş; Streamlit Community Cloud'un 1 GB bellek sınırı için geliştirilen hafif bulut modunda ise "
            f"39/40 (%97,5) başarı ve 16,2 ms ortalama arama gecikmesiyle canlıya alınmıştır."
        )
        self.p(
            "Erişim Destekli Üretim (RAG), TİTCK Kullanma Talimatı, BERTurk, Klinik Risk Sınıflandırma, İlaç-İlaç Etkileşimi, Türkçe Doğal Dil İşleme.",
            bold_prefix="Anahtar Kelimeler: ",
        )

        # İÇİNDEKİLER & LİSTELER
        self.h1("İÇİNDEKİLER", page_break=True)
        toc_items = [
            "ÖZET",
            "İÇİNDEKİLER",
            "KISALTMALAR LİSTESİ",
            "BÖLÜM 1. GİRİŞ",
            "  1.1 Problemin Tanımı ve Klinik Önemi",
            "  1.2 Projenin Amacı ve Kapsamı",
            "  1.3 Özgün Katkılar",
            "BÖLÜM 2. LİTERATÜR TARAMASI VE KURAMSAL ÇERÇEVE",
            "  2.1 Sağlık Alanında Büyük Dil Modelleri ve Halüsinasyon Riski",
            "  2.2 Erişim Destekli Üretim (RAG) ve Hibrit Arama Yaklaşımları",
            "  2.3 Türkçe Klinik Doğal Dil İşleme ve BERTurk",
            "  2.4 İlaç-İlaç Etkileşim Sistemleri ve Resmi TİTCK Belgeleri",
            "BÖLÜM 3. VERİ SETİ OLUŞTURMA VE ÖN İŞLEME",
            "  3.1 TİTCK Resmi KÜB/KT Kataloğunun Çekilmesi",
            "  3.2 Etken Madde Bazlı Tekilleştirme ve PDF Doğrulama",
            "  3.3 Yapısal Bölüm Ayrıştırma ve Türkçe Karakter Normalizasyonu",
            "BÖLÜM 4. SİSTEM MİMARİSİ VE YÖNTEM",
            "  4.1 Uçtan Uca Sistem Mimarisi",
            "  4.2 Çok Kademeli İlaç Tespit ve Türkçe Fonetik Bulanık Eşleştirme",
            "  4.3 24 Farmakolojik Sınıf Köprüsü ve Çoklu Etkileşim Matrisi",
            "  4.4 Soru Niyeti Yönlendirmeli Hibrit RAG ve Sorgu Genişletme",
            "  4.5 BERTurk v2 Klinik Risk Sınıflandırıcısı ve Acil Kırmızı Bayrak Katmanı",
            "  4.6 Çift Modlu Dağıtım: Yerel GPU ve Streamlit Cloud Hafif Mod",
            "BÖLÜM 5. UYGULAMA ARAYÜZÜ VE CANLI EKRAN GÖRÜNTÜLERİ",
            "BÖLÜM 6. DENEYSEL SONUÇLAR VE DEĞERLENDİRME",
            "  6.1 BERTurk v1 vs v2 Karşılaştırması ve Karmaşıklık Matrisi",
            "  6.2 40 Senaryoluk Uçtan Uca Değerlendirme ve Bilgi Erişim Metrikleri",
            "  6.3 Kısıtlar ve Hata Analizi",
            "BÖLÜM 7. SONUÇ VE GELECEK ÇALIŞMALAR",
            "KAYNAKÇA",
            "EK A. PROJE KAYNAK KODU VE GITHUB ERİŞİMİ",
        ]
        for line in toc_items:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.25
            r = p.add_run(line)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            if not line.startswith("  "):
                r.bold = True

        self.h2("KISALTMALAR LİSTESİ")
        abbr = [
            ("TİTCK", "Türkiye İlaç ve Tıbbi Cihaz Kurumu"),
            ("KT", "Kullanma Talimatı (Hasta Odaklı Resmi Prospektüs)"),
            ("KÜB", "Kısa Ürün Bilgisi (Sağlık Profesyoneli Odaklı Belge)"),
            ("RAG", "Retrieval-Augmented Generation (Erişim Destekli Üretim)"),
            ("LLM", "Large Language Model (Büyük Dil Modeli)"),
            ("DDI", "Drug-Drug Interaction (İlaç-İlaç Etkileşimi)"),
            ("NSAİİ", "Steroid Olmayan Antiinflamatuvar İlaçlar"),
            ("PPI", "Proton Pompa İnhibitörü (Mide Koruyucu)"),
            ("SSRI / SNRI", "Seçici Serotonin / Serotonin-Noradrenalin Geri Alım İnhibitörü"),
            ("BM25", "Best Matching 25 (Olasılıksal Kelime Tabanlı Bilgi Erişim Fonksiyonu)"),
            ("MRR", "Mean Reciprocal Rank (Ortalama Ters Sıra)"),
            ("LoRA", "Low-Rank Adaptation (Düşük Dereceli Uyarlama)"),
        ]
        self.table("Kısaltmalar Tablosu", ["Kısaltma", "Açıklama"], [[k, v] for k, v in abbr])

        # ==================== BÖLÜM 1 ====================
        self.h1("BÖLÜM 1. GİRİŞ")
        self.h2("1.1 Problemin Tanımı ve Klinik Önemi")
        self.p(
            "Polifarmasi (birden fazla ilacın eş zamanlı kullanımı) ve reçetesiz ağrı kesici, soğuk algınlığı veya mide koruyucu "
            "ilaçların yaygın kullanımı, istenmeyen ilaç-ilaç etkileşimleri ve yanlış dozaj kaynaklı önlenebilir klinik risklerin "
            "başlıca nedenlerindendir. Türkiye'de hastaların ilaç kullanımı hakkında resmi başvuru kaynağı, Türkiye İlaç ve Tıbbi "
            "Cihaz Kurumu (TİTCK) tarafından onaylanan Kullanma Talimatı (KT) belgeleridir. Ancak bu belgeler çoğu zaman 6 ile 15 "
            "sayfa arasında değişen yoğun teknik metinler içermekte; hasta örneğin 'Apranax ile Coraspin birlikte içilir mi?' veya "
            "'Hamileliğimin son ayında bu ilacı kullanabilir miyim?' gibi somut bir sorunun yanıtını hızlıca bulmakta zorlanmaktadır."
        )
        self.p(
            "Son yıllarda yaygınlaşan genel amaçlı Büyük Dil Modelleri (LLM), hastaların sorularını sade bir Türkçeyle "
            "yanıtlayabilmektedir; ancak bu modellerin eğitim verileri güncel Türkiye ruhsat belgelerine bağlı değildir. Sonuç olarak "
            "modeller, Türkiye'deki yerel ticari marka adlarını yanlış etken maddelerle eşleştirebilmekte, prospektüste yer almayan "
            "dozaj veya etkileşim iddiaları üretebilmekte (halüsinasyon) ve yanıtlarının resmi kaynağını doğrulayamamaktadır."
        )

        self.h2("1.2 Projenin Amacı ve Kapsamı")
        self.p(
            "Bu çalışmanın temel amacı, yalnızca resmi TİTCK Kullanma Talimatı (KT) metinlerine dayanan, kaynak gösterebilen, "
            "Türkçe hasta dilindeki yazım hatalarını ve eşdeğer marka adlarını anlayabilen, çoklu ilaç etkileşimlerini hem etken "
            "madde hem de farmakolojik sınıf düzeyinde analiz edebilen ve klinik risk seviyesini otomatik sınıflandırabilen bir "
            "web tabanlı İlaç Prospektüs Danışmanı geliştirmektir."
        )

        self.h2("1.3 Özgün Katkılar")
        self.bullet("Büyük Ölçekli Resmi Türkçe KT Veri Hattı: ", "15.973 satırlık TİTCK kataloğu otomatik çekilmiş, 1.441 tekil etken grubu için resmi KT PDF'leri ayrıştırılmış ve %95,4 oranında ayrı etkileşim bölümü çıkarılmıştır.")
        self.bullet("Tuz/Hidrat Normalizasyonu ve Fonetik Yazım Toleransı: ", "Birebir etken eşleşmesine ek olarak tuz/hidrat farklarını (örn. omeprazol sodyum → omeprazol) ve Türkçe fonetik yazım hatalarını (örn. Apranaks, Agumentin, Korsapin) çözen çok kademeli tespit motoru tasarlanmıştır.")
        self.bullet("24 Farmakolojik Sınıf Köprüsü ve Çoklu Etkileşim Matrisi: ", "Prospektüslerde tekil marka adı yerine 'NSAİİ', 'beta blokör', 'SSRI' gibi sınıf adlarıyla geçen etkileşimleri yakalayan sınıf sözlüğü ve 2–6 ilaçlık ikili matris analizi geliştirilmiştir.")
        self.bullet("BERTurk v2 Klinik Risk Sınıflandırıcısı: ", "İlaç bazlı sızıntısız bölünme ile 12.200 eğitim örneği üzerinde yeniden eğitilerek görülmemiş ilaç test setinde Macro-F1 %59,0'dan %99,0'a çıkarılmıştır.")
        self.bullet("Çift Modlu Üretim Mimarisi ve Gemini Tarzı Arayüz: ", "Yerelde RTX 4070 GPU + ChromaDB + BERTurk v2 + Ollama ile çalışan sistem, bulutta (Streamlit Cloud 1 GB RAM) sıfır-PyTorch bellek-içi BM25 + Gemini/Groq API moduna otomatik geçebilecek şekilde canlıya alınmıştır.")
        self.end_bullets()

        # ==================== BÖLÜM 2 ====================
        self.h1("BÖLÜM 2. LİTERATÜR TARAMASI VE KURAMSAL ÇERÇEVE")
        self.h2("2.1 Sağlık Alanında Büyük Dil Modelleri ve Halüsinasyon Riski")
        self.p(
            "Dönüştürücü (Transformer) mimarisi (Vaswani vd., 2017) üzerine kurulu Büyük Dil Modelleri, klinik özetleme ve hasta "
            "soru-cevap görevlerinde kayda değer başarı göstermiştir. Bununla birlikte tıbbi alan, hata toleransının son derece "
            "düşük olduğu yüksek riskli bir uygulamadır. Parametrik belleğe dayalı modeller, yerel ilaç markaları (ör. Türkiye'de "
            "yaygın olan Parol, Apranax, Arveles, Coraspin, Beloc) arasında karışıklık yaşayabilmekte ve kaynak göstermeden kesin "
            "ifadeler üretebilmektedir."
        )
        self.h2("2.2 Erişim Destekli Üretim (RAG) ve Hibrit Arama Yaklaşımları")
        self.p(
            "Lewis vd. (2020) tarafından önerilen Erişim Destekli Üretim (Retrieval-Augmented Generation — RAG), dil modelinin "
            "yanıtını harici ve doğrulanabilir bir bilgi tabanından getirilen pasajlara koşullandırarak halüsinasyonu belirgin "
            "biçimde azaltır. Yoğun vektör araması (Reimers ve Gurevych, 2019) anlamsal benzerlikte güçlüdür; ancak tıbbi "
            "metinlerde etken madde adları, doz birimleri ve 'yiyecek-içecek', 'greyfurt', 'varfarin' gibi kesin terimlerde "
            "BM25 benzeri sözcüksel (lexical) eşleştirme ile birleştirilen hibrit arama (Robertson ve Zaragoza, 2009) üst sıralama "
            "başarısını (MRR) anlamlı ölçüde artırır."
        )
        self.h2("2.3 Türkçe Klinik Doğal Dil İşleme ve BERTurk")
        self.p(
            "Türkçe, sondan eklemeli yapısı ve büyük/küçük 'I/İ/ı/i' harf duyarlılığı nedeniyle standart İngilizce odaklı "
            "NLP boru hatlarında özel ön işleme gerektirir. Schweter (2020) tarafından 35 GB Türkçe derlem üzerinde önceden "
            "eğitilmiş BERTurk (`dbmdz/bert-base-turkish-cased`), Türkçe metin sınıflandırma görevlerinde güçlü bir temel "
            "oluşturmaktadır. Bu çalışmada BERTurk, klinik risk kategorizasyonu (Bilgi/Kullanım, Genel Yan Etki, Yüksek Risk/Acil, "
            "İlaç Etkileşimi) için alan-özgü verilerle ince ayarlanmıştır."
        )
        self.h2("2.4 İlaç-İlaç Etkileşim Sistemleri ve Resmi TİTCK Belgeleri")
        self.p(
            "TİTCK, ruhsatlı her beşeri tıbbi ürün için sağlık profesyonellerine yönelik Kısa Ürün Bilgisi (KÜB) ve hastalara "
            "yönelik sadeleştirilmiş Kullanma Talimatı (KT) yayınlamaktadır. Standart bir KT belgesi 5 ana bölümden oluşur: "
            "(1) Nedir ve ne için kullanılır, (2) Kullanmadan önce dikkat edilmesi gerekenler (alt başlık olarak 'Diğer ilaçlar ile "
            "birlikte kullanımı' içerir), (3) Nasıl kullanılır, (4) Olası yan etkiler ve (5) Saklanması. Bu çalışmada yalnızca "
            "hasta dostu KT belgeleri hedeflenmiş, KÜB belgeleri otomatik olarak filtrelenmiştir."
        )

        # ==================== BÖLÜM 3 ====================
        self.h1("BÖLÜM 3. VERİ SETİ OLUŞTURMA VE ÖN İŞLEME")
        self.h2("3.1 TİTCK Resmi KÜB/KT Kataloğunun Çekilmesi")
        self.p(
            "Veri toplama aşamasında TİTCK'nın resmi KÜB/KT sorgulama arayüzünün (`/kubkt`) arka planda kullandığı DataTables "
            "uç noktası (`/getkubktviewdatatable`) CSRF oturum belirteciyle incelenmiştir (`scripts/fetch_titck_kt.py`). Sayfalı "
            "isteklerle toplam 15.973 ruhsatlı ilaç satırından oluşan güncel katalog (`data/titck_catalog.json`) oluşturulmuştur. "
            "Her kayıt; kısa marka adı, tam ürün adı, etken madde, firma, KT onay tarihi ve resmi PDF bağlantısını içermektedir."
        )
        self.h2("3.2 Etken Madde Bazlı Tekilleştirme ve PDF Doğrulama")
        self.p(
            "Aynı etken maddenin onlarca jenerik ve doz varyantını tekrar tekrar indirmek yerine katalog, normalize edilmiş etken "
            "madde anahtarına (`etken_key`) göre tekilleştirilmiş; hastane/aşı/parenteral ürünler dışlanarak günlük ayaktan "
            "tedavide yaygın kullanılan 1.443 benzersiz etken grubu için en güncel oral/standart KT PDF'leri indirilmiştir. "
            "İndirilen her PDF, PyMuPDF (`pymupdf`) ile açılıp metin okunabilirliği doğrulanmıştır. İşleme aşamasında KÜB formatında "
            "olduğu tespit edilen 2 dosya (`Kovipir` ve OCR'lı KÜB olan `Sibaris`) elenmiş, toplam **1.441 temiz KT belgesi** "
            "veritabanına dahil edilmiştir."
        )
        self.h2("3.3 Yapısal Bölüm Ayrıştırma ve Türkçe Karakter Normalizasyonu")
        self.p(
            "İlk ayrıştırma analizinde iki kritik veri kalitesi problemi tespit edilip çözülmüştür: (i) TİTCK tablolarındaki "
            "büyük harfli Latin/İngilizce marka ve etken adlarının (`LYRICA`, `AUGMENTIN`, `IBUPROFEN`) Türkçe küçük harfe "
            "çevrilirken `I → ı` dönüşümüne uğraması sonucu 450 ilaç adında ve 726 etken maddede bozuk noktasız `ı` oluştuğu "
            "görülmüştür (`Lyrıca`, `Augmentın`, `ıbuprofen`). Gerçek Türkçe kelimeleri (`balık yağı`, `sarmaşığı`, `arıtılmış`, "
            "`aşı` vb.) koruyan akıllı yazım düzeltici (`ilac_yazi_duzelt`) ile bozuk ilaç adı sayısı 450'den 0'a indirilmiştir. "
            "(ii) İçindekiler (TOC) bölgesine geri düşme, başlık içi satır sonları ve 'dikkat etmeniz gerekenler' / 'niçin "
            "kullanılır' / 'Diğer ilaçlarla ile birlikte kullanımı' gibi resmi PDF varyasyonları için düzenli ifadeler genişletilmiş; "
            "böylece ayrı `ilac_etkilesimleri` bölümü çıkarılan ilaç oranı %94,2'den **%95,4'e (1.375 / 1.441)** yükselmiştir."
        )

        self.table(
            "Tablo 1. Oluşturulan TİTCK Prospektüs Veri Kümesi İstatistikleri",
            ["Özellik", "Değer"],
            [
                ["TİTCK Resmi Katalog Satır Sayısı", f"{dq['catalog_rows']:,}"],
                ["İşlenen Temiz Resmi KT (PDF) Sayısı", f"{dq['db_drugs']:,}"],
                ["ChromaDB Toplam İndekslenen Parça (Chunk)", f"{dq['chroma_chunks']:,}"],
                ["Ayrı 'İlaç Etkileşimleri' Bölümü Olan KT", f"{dq['has_etkilesim_count']:,} / {dq['db_drugs']:,} (%{dq['has_etkilesim_pct']})"],
                ["Farmakolojik Sınıfa Atanan İlaç Sayısı (24 Sınıf)", f"{dq['classified_pharma_drugs']:,}"],
                ["Katalog Birebir Etken Kapsamı", f"{dq['catalog_exact_matched']:,} satır (%66,9)"],
                ["Tuz/Hidrat Normalizasyonu ile Ek Kapsam", f"+{dq['catalog_salt_matched']:,} satır (Toplam %{dq['catalog_coverage_pct']})"],
                ["Bulut Dağıtım Sıkıştırılmış Veri Boyutu (.json.gz)", "6,78 MB (Ham JSON: 26,98 MB)"],
            ],
        )

        self.figure(
            "sekil_02_veri_seti_dagilimi.png",
            "Şekil 1. 1.441 TİTCK KT içindeki en yaygın 12 farmakolojik sınıf (sol) ve 15.973 satırlık katalog kapsamı (sağ).",
            width_inches=6.1,
        )

        # ==================== BÖLÜM 4 ====================
        self.h1("BÖLÜM 4. SİSTEM MİMARİSİ VE YÖNTEM")
        self.h2("4.1 Uçtan Uca Sistem Mimarisi")
        self.p(
            "Sistem, modüler ve bakım kolaylığı yüksek iki ana katman üzerine kurulmuştur: saf klinik NLP, erişim, etkileşim "
            "ve risk motorunu barındıran `app/clinical_nlp.py` çekirdeği ile Gemini esinli kullanıcı arayüzünü ve çoklu LLM "
            "bağlantılarını yöneten `app/app.py` sunum katmanı. Uçtan uca veri akışı Şekil 2'de gösterilmektedir."
        )
        self.figure(
            "sekil_01_sistem_mimarisi.png",
            "Şekil 2. İlaç Prospektüs Danışmanı uçtan uca Hibrit RAG, farmakolojik sınıf köprüsü ve klinik risk analizi mimarisi.",
            width_inches=6.1,
        )

        self.h2("4.2 Çok Kademeli İlaç Tespit ve Türkçe Fonetik Bulanık Eşleştirme")
        self.p(
            "Kullanıcının doğal Türkçe sorusundan ilaç adlarını yüksek kesinlikle çıkarabilmek için 5 aşamalı bir boru hattı "
            "tasarlanmıştır: (1) Türkçe çekim eki soyma (`Parol'u`, `Apranax'ın`, `Augmentinle` → kök adaylar) sonrası doğrudan "
            "KT veritabanı marka eşleşmesi, (2) tek etken maddeli ilaçlar için etken madde eşleşmesi (`ibuprofen → Nurofen`), "
            "(3) 15.973 satırlık TİTCK kataloğu üzerinden birebir etken (`Minoset → Parol`) veya tuz/hidrat kök etken eşleşmesi "
            "(`Omizol [omeprazol sodyum] → Prosek [omeprazol]`), (4) güncel katalogdan çıkmış ancak halk arasında sık sorulan "
            "tarihi marka köprüsü (`Coumadin → Warfmadin [varfarin sodyum]`) ve (5) Türkçe fonetik dönüşüm (`c↔k`, `x↔ks`, `ph↔f`, "
            "`y↔i`) destekli yüksek eşikli (`>= 0,82`) bulanık eşleştirme (`Apranaks → Apranax`, `Agumentin → Augmentin`, "
            "`Korsapin → Coraspin`, `Ventolyn → Ventolin`)."
        )

        self.h2("4.3 24 Farmakolojik Sınıf Köprüsü ve Çoklu Etkileşim Matrisi")
        self.p(
            "Resmi prospektüsler etkileşim uyarılarında her ticari markayı tek tek sıralamak yerine çoğu zaman farmakolojik grup "
            "adlarını kullanır (ör. Apranax KT'si 'beta blokörlerin etkisini azaltabilir' veya 'SSRI grubu ilaçlarla kanama riski "
            "artar' der ancak 'Beloc' veya 'Cipralex' yazmaz). Bu boşluğu kapatmak amacıyla 24 temel farmakolojik sınıf (NSAİİ, "
            "Antiagregan, Antikoagülan, Beta Blokör, ACE İnhibitörü, ARB, Diüretik, SSRI/SNRI, Kortikosteroid, PPI, Statin, "
            "Kinolon, Makrolid, Opioid, Benzodiazepin vb.) ve klinik açıdan kritik sınıf çifti kuralları tanımlanmıştır. Çoklu "
            "etkileşim analiz motoru (`coklu_etkilesim_analiz`), kullanıcının seçtiği 2 ile 6 ilaç arasındaki tüm ikili "
            "kombinasyonları sınıf kuralları ve resmi KT etkileşim pasajlarıyla birleştirerek 'Yüksek Risk', 'Dikkat' veya "
            "'Belirgin Uyarı Yok' şeklinde sınıflandırmaktadır."
        )

        self.h2("4.4 Soru Niyeti Yönlendirmeli Hibrit RAG ve Sorgu Genişletme")
        self.p(
            "Tekil embedding aramasında hastaların günlük ifadeleri ('aç mı tok mu', 'günde en fazla kaç tane') ile resmi "
            "prospektüs başlıkları ('yiyecek ve içecek ile kullanılması', 'uygun kullanım ve doz/uygulama sıklığı') arasında "
            "sözcüksel kopukluk yaşanabilmektedir. Bu sorunu gidermek için: (i) `sorgu_genislet()` fonksiyonu hasta sorgusunu "
            "resmi KT eşanlamlılarıyla zenginleştirir, (ii) `soru_bolum_niyeti()` soruyu hedef KT bölümüne yönlendirir ve "
            "(iii) nihai sıralama skoru yoğun vektör kosinüs benzerliği + BM25 benzeri kelime örtüşmesi + bölüm/sınıf bonusu "
            "bileşimiyle hesaplanır. Böylece örneğin 'Parol aç mı tok mu?' sorusunda 'PAROL'un yiyecek ve içecek ile kullanılması' "
            "pasajı doğrudan 1. sırada getirilmektedir."
        )

        self.h2("4.5 BERTurk v2 Klinik Risk Sınıflandırıcısı ve Acil Kırmızı Bayrak Katmanı")
        self.p(
            "İlk prototipte yalnızca 13 ilacın 1.301 prospektüs cümlesiyle eğitilmiş BERTurk v1 modeli, hasta sorularında düşük "
            "genelleme göstermiş ve 'Lyrica ne için kullanılır?' gibi masum bilgi sorularında dahi yanlış yüksek risk alarmları "
            "üretmiştir. Bu çalışmada `scripts/train_berturk_v2.py` ile 1.441 resmi KT belgesinden ilaç bazlı sızıntısız bölünme "
            "(%80 eğitim, %10 doğrulama, %10 test ilaçları) uygulanarak 4 sınıfta tam dengeli **12.200 eğitim, 1.880 doğrulama ve "
            "1.880 test** örneği oluşturulmuştur. Veri setine hem prospektüs cümleleri hem de gerçekçi hasta soru kalıpları dahil "
            "edilmiş; `dbmdz/bert-base-turkish-cased` modeli RTX 4070 GPU üzerinde FP16 karma hassasiyetle 3 epoch (batch=32, "
            "lr=2.5e-5, label smoothing=0.05, cosine schedule) ince ayarlanmıştır. Üretim ortamında BERTurk v2 çıktısı, acil "
            "kırmızı bayrak belirtilerini (`yüz/boğaz şişmesi`, `nefes alamama`, `siyah dışkı / mide kanaması`, `bayılma`) ve "
            "yalnızca gebelik/emzirme cümlelerine odaklanan paragraf-tabanlı güvenlik kuralını içeren hibrit bir katmanla "
            "desteklenmiştir."
        )

        self.h2("4.6 Çift Modlu Dağıtım: Yerel GPU ve Streamlit Cloud Hafif Mod")
        self.p(
            "Proje hem yerel geliştirme ortamında (RTX 4070 + ChromaDB + BERTurk v2 + Ollama / Qwen2.5 LoRA) hem de ücretsiz "
            "bulut ortamında (Streamlit Community Cloud, 1 GB RAM sınırı) kesintisiz çalışacak şekilde tasarlanmıştır. Bulutta "
            "`chromadb` ve `torch` paketleri yüklenmeden `ClinicalRAGEngine` otomatik olarak sıkıştırılmış `prospektusler.json.gz` "
            "(6,78 MB) üzerinde bellek-içi BM25 + bölüm niyeti + farmakolojik sınıf motoruna geçmekte; yanıt üretimi için de "
            "sıfır ek bağımlılıkla çalışan Google Gemini API ve Groq API (Llama-3.3-70B) REST istemcilerini kullanmaktadır."
        )

        # ==================== BÖLÜM 5 ====================
        self.h1("BÖLÜM 5. UYGULAMA ARAYÜZÜ VE CANLI EKRAN GÖRÜNTÜLERİ")
        self.p(
            "Kullanıcı arayüzü, hastaların teknik karmaşıklık yaşamadan doğal bir sohbet deneyimi elde edebilmesi için modern "
            "Gemini tasarım dilinden esinlenerek Koyu Mod ve Parlak Mod destekli olarak geliştirilmiştir. Sol menüde yeni sohbet, "
            "kalıcı sohbet geçmişi, isteğe bağlı Hasta Profili filtreleri (Hamilelik, Emzirme, Mide Hassasiyeti, Böbrek/Karaciğer, "
            "Kan Sulandırıcı), tema geçişi ve gizli ayarlar yer almaktadır. Aşağıda canlı uygulamadan alınmış 5 temel ekran "
            "görüntüsü sunulmaktadır."
        )

        self.figure(
            "ekran_01_ana_ekran_koyu.png",
            "Şekil 3. İlaç Danışmanı Gemini tarzı Koyu Mod karşılama ekranı, sol gezinme paneli ve hızlı örnek soru çipleri.",
            width_inches=6.0,
        )
        self.figure(
            "ekran_02_sohbet_etkilesim.png",
            "Şekil 4. 'Apranax ile Coraspin birlikte içilir mi?' sorgusunda ikili etkileşim yanıtı, klinik risk rozeti, resmi TİTCK KT kaynakları ve akıllı takip sorusu çipleri.",
            width_inches=6.0,
        )
        self.figure(
            "ekran_03_ilac_karsilastirma.png",
            "Şekil 5. Yan Yana İlaç Karşılaştırma ekranı (Apranax vs Arveles): otomatik çift NSAİİ yüksek risk uyarısı ve bölümlere ayrılmış prospektüs kartları.",
            width_inches=6.0,
        )
        self.figure(
            "ekran_04_coklu_etkilesim_matrisi.png",
            "Şekil 6. Çoklu İlaç Etkileşim Kontrolü ekranı (Apranax + Coraspin + Beloc Zok): tüm ikili çiftler için risk seviyesi özeti ve sınıf bazlı uyarı kartları.",
            width_inches=6.0,
        )
        self.figure(
            "ekran_05_ilac_rehberi_parlak.png",
            "Şekil 7. Parlak Mod görünümünde İlaç Rehberi ve Muadil Listesi ekranı (Parol için TİTCK kataloğundaki 73 birebir muadil marka ve resmi KT bağlantıları).",
            width_inches=6.0,
        )

        # ==================== BÖLÜM 6 ====================
        self.h1("BÖLÜM 6. DENEYSEL SONUÇLAR VE DEĞERLENDİRME")
        self.h2("6.1 BERTurk v1 vs v2 Karşılaştırması ve Karmaşıklık Matrisi")
        self.p(
            "Aynı 1.880 örneklik (eğitimde hiç görülmemiş ilaçlardan oluşan) test seti üzerinde BERTurk v1 ve BERTurk v2 "
            "modellerinin karşılaştırmalı sonuçları Tablo 2 ve Şekil 8'de sunulmuştur. Veri ölçeğinin 13 ilaçtan 1.441 KT'ye "
            "çıkarılması ve hasta sorusu kalıplarının dengeli biçimde eklenmesiyle genel doğruluk %58,5'ten **%99,0'a**, "
            "hasta sorusu Macro-F1 skoru ise %48,3'ten **%100,0'e** yükselmiştir."
        )
        self.table(
            "Tablo 2. BERTurk v1 ve v2 Modellerinin Görülmemiş İlaç Test Seti (N=1.880) Performans Karşılaştırması",
            ["Metrik", "BERTurk v1 (13 İlaç / 1.301 Cümle)", "BERTurk v2 (1.441 KT / 12.200 Örnek)", "İyileşme"],
            [
                ["Genel Doğruluk (Accuracy)", f"%{v1['accuracy']*100:.1f}", f"%{v2['accuracy']*100:.1f}", f"+{(v2['accuracy']-v1['accuracy'])*100:.1f} puan"],
                ["Genel Macro-F1", f"%{v1['macro_f1']*100:.1f}", f"%{v2['macro_f1']*100:.1f}", f"+{(v2['macro_f1']-v1['macro_f1'])*100:.1f} puan"],
                ["Prospektüs Alt Kümesi F1 (N=1.400)", f"%{v1['by_source_type']['prospektus']['macro_f1']*100:.1f}", f"%{v2['by_source_type']['prospektus']['macro_f1']*100:.1f}", f"+{(v2['by_source_type']['prospektus']['macro_f1']-v1['by_source_type']['prospektus']['macro_f1'])*100:.1f} puan"],
                ["Hasta Sorusu Alt Kümesi F1 (N=480)", f"%{v1['by_source_type']['hasta_sorusu']['macro_f1']*100:.1f}", f"%{v2['by_source_type']['hasta_sorusu']['macro_f1']*100:.1f}", f"+{(v2['by_source_type']['hasta_sorusu']['macro_f1']-v1['by_source_type']['hasta_sorusu']['macro_f1'])*100:.1f} puan"],
                ["Sınıf F1 — BILGI_KULLANIM", f"%{v1['per_class_f1']['BILGI_KULLANIM']*100:.1f}", f"%{v2['per_class_f1']['BILGI_KULLANIM']*100:.1f}", f"+{(v2['per_class_f1']['BILGI_KULLANIM']-v1['per_class_f1']['BILGI_KULLANIM'])*100:.1f} puan"],
                ["Sınıf F1 — YAN_ETKI_GENEL", f"%{v1['per_class_f1']['YAN_ETKI_GENEL']*100:.1f}", f"%{v2['per_class_f1']['YAN_ETKI_GENEL']*100:.1f}", f"+{(v2['per_class_f1']['YAN_ETKI_GENEL']-v1['per_class_f1']['YAN_ETKI_GENEL'])*100:.1f} puan"],
                ["Sınıf F1 — YUKSEK_RISK_ACIL", f"%{v1['per_class_f1']['YUKSEK_RISK_ACIL']*100:.1f}", f"%{v2['per_class_f1']['YUKSEK_RISK_ACIL']*100:.1f}", f"+{(v2['per_class_f1']['YUKSEK_RISK_ACIL']-v1['per_class_f1']['YUKSEK_RISK_ACIL'])*100:.1f} puan"],
                ["Sınıf F1 — ILAC_ETKILESIMI", f"%{v1['per_class_f1']['ILAC_ETKILESIMI']*100:.1f}", f"%{v2['per_class_f1']['ILAC_ETKILESIMI']*100:.1f}", f"+{(v2['per_class_f1']['ILAC_ETKILESIMI']-v1['per_class_f1']['ILAC_ETKILESIMI'])*100:.1f} puan"],
            ],
        )
        self.figure("sekil_03_berturk_v1_vs_v2.png", "Şekil 8. BERTurk v1 ve v2 klinik risk sınıflandırıcılarının test seti başarı karşılaştırması.", width_inches=5.7)
        self.figure("sekil_04_berturk_confusion_matrix.png", "Şekil 9. Görülmemiş 1.880 test örneği üzerinde BERTurk v1 (sol) ve BERTurk v2 (sağ) karmaşıklık matrisleri.", width_inches=6.1)

        self.h2("6.2 40 Senaryoluk Uçtan Uca Değerlendirme ve Bilgi Erişim Metrikleri")
        self.p(
            "Sistemin gerçek hasta kullanımı sırasındaki doğruluğunu ölçmek için 8 farklı kategoride 40 senaryoluk otomatik "
            "değerlendirme paketi (`scripts/evaluate_system.py`) geliştirilmiştir. Testler; tek ilaç kullanımı, katalog eşdeğer "
            "çözümleme, tuz eşdeğeri, Türkçe yazım hatası toleransı, ikili etkileşim, çoklu etkileşim matrisi, acil klinik risk / "
            "yanlış alarm koruması (ör. Parol gebelikte yanlış kırmızı alarm vermemeli, Apranax vermeli) ve çok turlu bağlam "
            "izolasyonunu kapsamaktadır."
        )
        self.table(
            "Tablo 3. 40 Senaryoluk Uçtan Uca Değerlendirme Sonuçları (Yerel GPU Tam Mod vs Bulut Hafif Mod)",
            ["Kategori / Metrik", "Senaryo Sayısı", "Yerel GPU Modu (ChromaDB + BERTurk v2)", "Bulut Hafif Mod (BM25 + Kural)"],
            [
                ["Tek İlaç Kullanım / Dozaj / Yan Etki", "6", "6 / 6 (%100,0)", "6 / 6 (%100,0)"],
                ["Katalog Eşdeğer Marka Çözümleme", "3", "3 / 3 (%100,0)", "3 / 3 (%100,0)"],
                ["Tuz/Hidrat Kök Etken Eşleştirme", "3", "3 / 3 (%100,0)", "2 / 3 (%66,7)"],
                ["Türkçe Fonetik Yazım Hatası Toleransı", "4", "4 / 4 (%100,0)", "4 / 4 (%100,0)"],
                ["İkili İlaç & Sınıf Köprülü Etkileşim", "8", "8 / 8 (%100,0)", "8 / 8 (%100,0)"],
                ["Klinik Risk, Acil Bayrak & Hasta Profili", "8", "8 / 8 (%100,0)", "8 / 8 (%100,0)"],
                ["Uydurma İlaç Güvenliği & Bağlam İzolasyonu", "5", "5 / 5 (%100,0)", "5 / 5 (%100,0)"],
                ["Çoklu İlaç Etkileşim Matrisi (3 İlaçlı)", "3", "3 / 3 (%100,0)", "3 / 3 (%100,0)"],
                ["TOPLAM GENEL SKOR", "40", "40 / 40 (%100,0)", "39 / 40 (%97,5)"],
                ["Retrieval Recall@4", "33", f"%{ir['recall_at_4']*100:.1f} (33/33)", "%97,0 (32/33)"],
                ["Retrieval MRR@4", "33", f"{ir['mrr_at_4']:.3f}", "0,864"],
                ["Ortalama Sorgu Gecikmesi", "37", f"{EVAL_REPORT['summary']['avg_latency_ms']} ms", "16,2 ms"],
            ],
        )
        self.figure("sekil_05_sistem_degerlendirme.png", "Şekil 10. 40 senaryoluk kategori başarı dağılımı (sol) ve Yerel GPU vs Bulut Hafif Mod karşılaştırması (sağ).", width_inches=6.1)

        self.h2("6.3 Kısıtlar ve Hata Analizi")
        self.p(
            "Sistemin bilinen üç temel kısıtı bulunmaktadır: (1) İndirilen 1.441 KT belgesi ayaktan tedavide sık kullanılan "
            "etken gruplarının büyük çoğunluğunu (katalogda %68,1) kapsamakla birlikte, hastane içi kemoterapi, aşı ve nadir "
            "parenteral ilaçlar kapsam dışındadır; veritabanında olmayan bir ilaç sorulduğunda sistem halüsinasyon yapmak yerine "
            "açıkça kayıt bulunmadığını bildirir. (2) 1.441 PDF'in %4,6'sında (66 belge) eski taranmış OCR kalitesi nedeniyle "
            "ayrı etkileşim alt başlığı tespit edilememiş, bu belgelerde tüm metin üzerinden arama yapılmıştır. (3) Üretilen "
            "yanıtlar tıbbi tanı veya reçete yerine geçmez; sistem yalnızca resmi TİTCK prospektüs bilgisine erişimi kolaylaştırır."
        )

        # ==================== BÖLÜM 7 ====================
        self.h1("BÖLÜM 7. SONUÇ VE GELECEK ÇALIŞMALAR")
        self.p(
            "Bu bitirme tezinde, Türkiye'deki hastaların ilaç kullanma talimatlarına doğal, hızlı ve güvenli biçimde erişebilmesi "
            "için resmi TİTCK verilerine dayanan uçtan uca bir klinik yapay zeka danışmanı geliştirilmiştir. Veri toplama, "
            "temizleme, vektör indeksleme, farmakolojik sınıf köprüsü, BERTurk v2 risk sınıflandırması, çoklu etkileşim matrisi, "
            "yan yana karşılaştırma ve bulut dağıtım aşamalarının tamamı nicel değerlendirme metrikleriyle doğrulanmıştır."
        )
        self.p("Gelecek çalışmalarda sistemin şu yönlerde genişletilmesi planlanmaktadır:")
        self.bullet("Görsel Reçete / İlaç Kutusu Tanıma (OCR): ", "Hastaların ilaç kutusu fotoğrafını yükleyerek tek tıkla çoklu etkileşim matrisine aktarabilmesi.")
        self.bullet("Klinik Uzman Doğrulaması: ", "Eczacı ve hekimlerden oluşan bir değerlendirme paneliyle LLM yanıtlarının klinik doğruluk ve anlaşılabilirlik skorlarının (Likert ölçeği) ölçülmesi.")
        self.bullet("Otomatik Periyodik TİTCK Senkronizasyonu: ", "GitHub Actions ile haftalık olarak TİTCK güncellemelerinin izlenip yeni onaylanan KT belgelerinin otomatik eklenmesi.")
        self.bullet("Otomatik Kaynak Sadakati (Faithfulness) Denetimi: ", "LLM çıktısındaki her iddianın getirilen KT cümleleriyle NLI (Natural Language Inference) modeli üzerinden otomatik doğrulanması.")
        self.end_bullets()

        # ==================== KAYNAKÇA ====================
        self.h1("KAYNAKÇA")
        refs = [
            "Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. International Conference on Learning Representations (ICLR).",
            "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. Advances in Neural Information Processing Systems (NeurIPS), 33, 9459–9474.",
            "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP), 3982–3992.",
            "Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389.",
            "Schweter, S. (2020). BERTurk — BERT models for Turkish. Zenodo. https://doi.org/10.5281/zenodo.3770924",
            "TİTCK — Türkiye İlaç ve Tıbbi Cihaz Kurumu. (2026). Resmi Kısa Ürün Bilgisi (KÜB) ve Kullanma Talimatı (KT) Veritabanı. T.C. Sağlık Bakanlığı. https://www.titck.gov.tr/kubkt",
            "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. Advances in Neural Information Processing Systems (NeurIPS), 30.",
        ]
        for ref in refs:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.first_line_indent = Cm(-0.8)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.3
            r = p.add_run(ref)
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            self.md_lines.append(f"- {ref}")
        self.md_lines.append("")

        # ==================== EK A: GITHUB LİNKİ ====================
        self.h1("EK A. PROJE KAYNAK KODU VE GITHUB ERİŞİMİ", page_break=False)
        self.p(
            "Bu bitirme tezi kapsamında geliştirilen tüm kaynak kodları, TİTCK veri toplama ve ayrıştırma betikleri, "
            "BERTurk v2 eğitim kodu, 40 senaryoluk otomatik değerlendirme paketi, sıkıştırılmış 1.441 KT veri kümesi ve "
            "Streamlit Cloud dağıtım yapılandırması açık kaynak olarak aşağıdaki GitHub deposunda paylaşılmıştır:"
        )

        p_link = self.doc.add_paragraph()
        p_link.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_link.paragraph_format.space_before = Pt(4)
        p_link.paragraph_format.space_after = Pt(10)
        rl = p_link.add_run("GitHub Deposu: ")
        rl.bold = True
        rl.font.name = "Times New Roman"
        rl.font.size = Pt(12)
        add_hyperlink(p_link, GITHUB_URL, GITHUB_URL)

        self.md_lines.extend([
            f"**GitHub Deposu:** [{GITHUB_URL}]({GITHUB_URL})",
            "",
        ])

        self.doc.save(str(DOCX_OUT))
        MD_OUT.write_text("\n".join(self.md_lines), encoding="utf-8")
        print(f"Word tez belgesi oluşturuldu: {DOCX_OUT} ({DOCX_OUT.stat().st_size / (1024*1024):.2f} MB)")
        print(f"Markdown tez belgesi oluşturuldu: {MD_OUT} ({MD_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    ThesisBuilder().build()
