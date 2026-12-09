"""Interface languages of the DSS: English (default) and Turkish.

The English text itself is the key; t() returns the Turkish version when lang == "tr".
Placeholders such as {p} are filled after the translation is chosen.
"""

DEFAULT_LANG = "en"
LANGS = ("en", "tr")


def other_lang(lang):
    return "tr" if lang == "en" else "en"


def t(text, lang=DEFAULT_LANG, **values):
    out = TR.get(text, text) if lang == "tr" else text
    return out.format(**values) if values else out


TR = {
    # ---------- header, status and tabs ----------
    "# Risk-Aware AI-Supported Supplier Selection DSS\nLearns supplier delay risk from past "
    "orders, ranks suppliers according to how much you care about risk, and explains why.":
        "# Risk-Duyarlı Yapay Zekâ Destekli Tedarikçi Seçim KDS\nTedarikçilerin gecikme riskini "
        "geçmiş siparişlerden öğrenir, tedarikçileri riske verdiğiniz öneme göre sıralar ve "
        "nedenini açıklar.",
    "**No data loaded.** Start in the *Data and mapping* tab.":
        "**Veri yüklenmedi.** *Veri ve eşleştirme* sekmesinden başlayın.",
    "Data": "Veri",
    "Shipments": "Sevkiyat",
    "Suppliers evaluated": "Değerlendirilen tedarikçi",
    "Late rate": "Gecikme oranı",
    "Mode": "Mod",
    "AI mode (machine-learning risk model)": "YZ modu (makine öğrenmesi risk modeli)",
    "Small-data mode (Bayesian risk estimate)": "Az veri modu (Bayesçi risk tahmini)",
    "USAID SCMS delivery history (case study)": "USAID SCMS teslimat geçmişi (vaka çalışması)",
    "demo small-business data (synthetic)": "küçük işletme örnek verisi (sentetik)",
    "1. Data and mapping": "1. Veri ve eşleştirme",
    "2. Supplier ranking": "2. Tedarikçi sıralaması",
    "3. Supplier scorecard": "3. Tedarikçi karnesi",
    "4. New order risk": "4. Yeni sipariş riski",

    # ---------- tab 1: data and mapping ----------
    "**Step 1:** upload a file (or use the demo). **Step 2:** check the column mapping. "
    "**Step 3:** click *Run analysis*.":
        "**1. adım:** bir dosya yükleyin (veya örnek veriyi kullanın). **2. adım:** sütun "
        "eşleştirmesini kontrol edin. **3. adım:** *Analizi çalıştır* düğmesine tıklayın.",
    "Upload CSV / Excel": "CSV / Excel yükle",
    "Read file": "Dosyayı oku",
    "Load demo small-business data (synthetic)": "Küçük işletme örnek verisini yükle (sentetik)",
    "No file loaded yet.": "Henüz dosya yüklenmedi.",
    "Loaded data: **{name}**": "Yüklenen veri: **{name}**",
    "**{name}** loaded: {rows} rows, {cols} columns. Check the column mapping below and click "
    "**Run analysis**.":
        "**{name}** yüklendi: {rows} satır, {cols} sütun. Aşağıdaki sütun eşleştirmesini "
        "kontrol edip **Analizi çalıştır** düğmesine tıklayın.",
    "**Demo small-business data** loaded (synthetic, {n} orders, {k} wholesalers). "
    "Click **Run analysis**.":
        "**Küçük işletme örnek verisi** yüklendi (sentetik, {n} sipariş, {k} toptancı). "
        "**Analizi çalıştır** düğmesine tıklayın.",
    "Please choose a file first.": "Lütfen önce bir dosya seçin.",
    "Error: could not read the file. Please upload a CSV or Excel file.":
        "Hata: dosya okunamadı. Lütfen CSV veya Excel dosyası yükleyin.",
    "Column mapping (required fields are marked with *)":
        "Sütun eşleştirme (zorunlu alanlar * ile işaretlidir)",
    "Advanced options": "Gelişmiş seçenekler",
    "Additional categorical columns for the AI model (optional)":
        "YZ modeli için ek kategorik sütunlar (isteğe bağlı)",
    "SCMS data: direct deliveries only": "SCMS verisi: yalnızca doğrudan teslimatlar",
    "Ignored for other datasets.": "Diğer veri setlerinde dikkate alınmaz.",
    "Minimum number of past orders per supplier": "Tedarikçi başına en az geçmiş sipariş sayısı",
    "Suppliers with fewer orders are not evaluated.":
        "Daha az siparişi olan tedarikçiler değerlendirilmez.",
    "Run analysis": "Analizi çalıştır",
    "Please load data first.": "Lütfen önce veri yükleyin.",
    "Error": "Hata",
    "**Analysis complete.** Continue with the **Supplier ranking** tab.":
        "**Analiz tamamlandı.** **Tedarikçi sıralaması** sekmesiyle devam edin.",
    "Delay risk is predicted by an AI model that learned from past deliveries.":
        "Gecikme riski, geçmiş teslimatlardan öğrenen bir yapay zekâ modeliyle tahmin edilir.",
    "There is not enough data for an AI model, so delay risk is estimated from each supplier's "
    "past late deliveries.":
        "Yapay zekâ modeli için yeterli veri yok; bu nedenle gecikme riski her tedarikçinin "
        "geçmişteki geç teslimatlarından tahmin edilir.",
    "{n} rows were skipped because their dates could not be read.":
        "Tarihleri okunamadığı için {n} satır atlandı.",
    "Overview": "Genel bakış",
    "Late delivery rate by year (%)": "Yıllara göre geç teslim oranı (%)",
    "Late delivery rate of the 10 largest suppliers (%)":
        "En büyük 10 tedarikçinin geç teslim oranı (%)",
    "Technical details: AI model performance": "Teknik ayrıntılar: YZ modelinin performansı",
    "Model comparison on later, unseen shipments":
        "Sonraki, modelin görmediği sevkiyatlarda model karşılaştırması",
    "**Small-data mode:** each supplier's risk is a Bayesian-smoothed late rate (suppliers "
    "with few orders are pulled towards the overall average).":
        "**Az veri modu:** her tedarikçinin riski Bayesçi düzeltilmiş gecikme oranıdır (az "
        "siparişi olan tedarikçiler genel ortalamaya doğru çekilir).",
    "**Validation:** models were trained on shipments up to {cut} ({n_train}) and tested on "
    "later, unseen shipments ({n_test}).\n\n**Selected model:** {best} (highest PR-AUC: "
    "{best_pr} vs. {base_pr} for the historical late rate baseline).\n\nPR-AUC measures how "
    "precisely rare late deliveries are caught; precision = share of 'late' warnings that "
    "were correct; recall = share of late deliveries that were caught.":
        "**Doğrulama:** modeller {cut} tarihine kadarki sevkiyatlarla ({n_train}) eğitildi ve "
        "sonraki, görülmemiş sevkiyatlarla ({n_test}) test edildi.\n\n**Seçilen model:** {best} "
        "(en yüksek PR-AUC: {best_pr}; geçmiş gecikme oranına dayanan taban yöntemde "
        "{base_pr}).\n\nPR-AUC, seyrek görülen geç teslimatların ne kadar isabetli "
        "yakalandığını ölçer; kesinlik = 'gecikecek' uyarılarının doğru çıkan payı; "
        "duyarlılık = geç teslimatların yakalanan payı.",
    "Model": "Model",
    "Precision": "Kesinlik",
    "Recall": "Duyarlılık",
    "Baseline: historical late rate": "Taban: geçmiş gecikme oranı",
    "Logistic Regression": "Lojistik regresyon",
    "Random Forest": "Rastgele orman",
    "Gradient Boosting (HGB)": "Gradyan artırma (HGB)",

    # ---------- generic data fields ----------
    "Supplier name": "Tedarikçi adı",
    "Promised / scheduled delivery date": "Planlanan teslim tarihi",
    "Actual delivery date": "Gerçek teslim tarihi",
    "Order date": "Sipariş tarihi",
    "Item / product": "Ürün",
    "Quantity": "Miktar",
    "Unit price": "Birim fiyat",
    "Line value (total amount)": "Kalem tutarı (toplam)",
    "Freight cost": "Navlun maliyeti",
    "Shipment mode": "Taşıma şekli",
    "Destination / region": "Varış yeri / bölge",
    "Returned / defective quantity": "İade / hatalı miktar",

    # ---------- tab 2: ranking ----------
    "How much do you care about delay risk? (λ)": "Gecikme riskine ne kadar önem veriyorsunuz? (λ)",
    "0 = ignore risk · 0.3 = moderate · 1 = only risk matters":
        "0 = riski dikkate alma · 0,3 = orta · 1 = yalnızca risk önemli",
    "Minimum number of past orders": "En az geçmiş sipariş sayısı",
    "Suppliers with fewer orders are not ranked.": "Daha az siparişi olan tedarikçiler sıralanmaz.",
    "Set your own priorities": "Kendi önceliklerinizi belirleyin",
    "How important is each criterion?": "Her kriter ne kadar önemli?",
    "Automatic (calculated from the data)": "Otomatik (veriden hesaplanır)",
    "My own priorities": "Kendi önceliklerim",
    "Select **My own priorities** for the sliders below to take effect. Only their relative "
    "sizes matter.":
        "Aşağıdaki kaydırıcıların etkili olması için **Kendi önceliklerim** seçeneğini seçin. "
        "Yalnızca birbirlerine göre büyüklükleri önemlidir.",
    "Update ranking": "Sıralamayı güncelle",
    "Full ranking (▲/▼ = places gained/lost compared with ignoring risk)":
        "Tam sıralama (▲/▼ = risk dikkate alınmadığı duruma göre kazanılan/kaybedilen sıra)",
    "Download ranking as CSV": "Sıralamayı CSV olarak indir",
    "Ranking file": "Sıralama dosyası",
    "Technical details: criteria weights": "Teknik ayrıntılar: kriter ağırlıkları",
    "Technical details: how ranks shift as λ changes":
        "Teknik ayrıntılar: λ değiştikçe sıraların değişimi",
    "Draw chart": "Grafiği çiz",
    "Technical details: robustness check (TOPSIS vs VIKOR vs SAW)":
        "Teknik ayrıntılar: sağlamlık kontrolü (TOPSIS, VIKOR ve SAW)",
    "Compare methods": "Yöntemleri karşılaştır",
    "Load data and run the analysis first.": "Önce veri yükleyip analizi çalıştırın.",
    "At least 3 suppliers are needed; lower the minimum shipments.":
        "En az 3 tedarikçi gerekli; en az sipariş sayısını düşürün.",
    "At least 3 suppliers are needed.": "En az 3 tedarikçi gerekli.",
    "Rank": "Sıra",
    "Supplier": "Tedarikçi",
    "Score": "Skor",
    "Change vs. ignoring risk": "Risk dikkate alınmadığı duruma göre değişim",
    "On-time %": "Zamanında %",
    "Risk score %": "Risk skoru %",
    "Criterion": "Kriter",
    "Group": "Grup",
    "Direction": "Yön",
    "Weight": "Ağırlık",
    "performance": "performans",
    "risk": "risk",
    "higher is better": "yüksek olması iyi",
    "lower is better": "düşük olması iyi",
    "Overall score (higher = better)": "Genel skor (yüksek = daha iyi)",
    "Top {n} suppliers (λ = {lam})": "İlk {n} tedarikçi (λ = {lam})",
    "risk-neutral": "riske nötr",
    "risk-averse": "riskten kaçınan",
    "moderately risk-averse": "orta düzeyde riskten kaçınan",
    "changes the ranking a lot": "sıralamayı büyük ölçüde değiştiriyor",
    "changes the ranking somewhat": "sıralamayı bir miktar değiştiriyor",
    "barely changes the ranking": "sıralamayı neredeyse hiç değiştirmiyor",
    "### Recommended supplier: {best}": "### Önerilen tedarikçi: {best}",
    "On-time delivery **{p}**": "Zamanında teslim **{p}**",
    " · chance of a late delivery **{p}**": " · gecikme olasılığı **{p}**",
    "Your setting: **{att}** (λ = {lam}).": "Ayarınız: **{att}** (λ = {lam}).",
    "If risk were ignored, this supplier would be **#{prev}**.":
        "Risk dikkate alınmasaydı bu tedarikçi **{prev}.** sırada olurdu.",
    "Taking risk into account {impact}: {k} supplier(s) drop because of their delay risk "
    "(▼ in the table).":
        "Riskin dikkate alınması {impact}: {k} tedarikçi gecikme riski nedeniyle geriliyor "
        "(tabloda ▼).",
    "Move the slider to the right to see how risk changes the ranking.":
        "Riskin sıralamayı nasıl değiştirdiğini görmek için kaydırıcıyı sağa çekin.",
    "Rank agreement between the current ranking and the risk-neutral ranking (λ = 0): "
    "Spearman ρ = {rho}. Ranking method: entropy/user weights + TOPSIS.":
        "Mevcut sıralama ile riske nötr sıralama (λ = 0) arasındaki uyum: Spearman ρ = {rho}. "
        "Sıralama yöntemi: entropi/kullanıcı ağırlıkları + TOPSIS.",
    "Risk attitude λ": "Risk tutumu λ",
    "Rank (1 = best)": "Sıra (1 = en iyi)",
    "How the ranking changes with risk attitude": "Risk tutumuna göre sıralamanın değişimi",
    "Same weights, three different MCDM methods (λ = {lam}).":
        "Aynı ağırlıklar, üç farklı ÇKKV yöntemi (λ = {lam}).",
    "Rank agreement TOPSIS–VIKOR: **ρ = {v}**, TOPSIS–SAW: **ρ = {s}**":
        "Sıra uyumu TOPSIS–VIKOR: **ρ = {v}**, TOPSIS–SAW: **ρ = {s}**",
    "All three methods recommend the same supplier: **{ans}**":
        "Üç yöntem de aynı tedarikçiyi öneriyor mu: **{ans}**",
    "Yes": "Evet",
    "No": "Hayır",

    # ---------- criteria ----------
    "Price": "Fiyat",
    "Product quality": "Ürün kalitesi",
    "On-time delivery": "Zamanında teslim",
    "Experience": "Deneyim",
    "Average delay": "Ortalama gecikme",
    "Delay predictability": "Gecikmenin öngörülebilirliği",
    "Predicted delay risk": "Tahmini gecikme riski",
    "Price index": "Fiyat endeksi",
    "Freight ratio": "Navlun oranı",
    "Defect-free delivery rate": "Kusursuz teslim oranı",
    "On-time delivery rate": "Zamanında teslim oranı",
    "Experience (log no. of shipments)": "Deneyim (log sevkiyat sayısı)",
    "Average delay (days)": "Ortalama gecikme (gün)",
    "Delay volatility (days)": "Gecikme oynaklığı (gün)",
    "Predicted risk score": "Tahmini risk skoru",

    # ---------- tab 3: scorecard ----------
    "Select a supplier to see its strengths, weaknesses and what drives its delay risk. "
    "The rank uses the settings of the ranking tab.":
        "Güçlü ve zayıf yönlerini ve gecikme riskini neyin belirlediğini görmek için bir "
        "tedarikçi seçin. Sıra, sıralama sekmesindeki ayarlara göre hesaplanır.",
    "Technical details: criterion values": "Teknik ayrıntılar: kriter değerleri",
    "Run the analysis first.": "Önce analizi çalıştırın.",
    "No data for this supplier.": "Bu tedarikçiye ait veri yok.",
    "typical supplier": "tipik tedarikçi",
    "better": "daha iyi",
    "worse": "daha kötü",
    " · currently **#{k} of {m}** suppliers": " · şu an {m} tedarikçi içinde **{k}.** sırada",
    "{n} past shipments": "{n} geçmiş sevkiyat",
    "Few past shipments: interpret with care.": "Geçmiş sevkiyat sayısı az: dikkatli yorumlayın.",
    "Strengths": "Güçlü yönler",
    "Weaknesses": "Zayıf yönler",
    "none": "yok",
    "Criterion values used by the ranking model (median of all evaluated suppliers for "
    "comparison):":
        "Sıralama modelinin kullandığı kriter değerleri (karşılaştırma için tüm değerlendirilen "
        "tedarikçilerin medyanı):",
    "Median": "Medyan",
    "Status": "Durum",
    "Better than ...% of suppliers": "Daha iyi olduğu tedarikçilerin yüzdesi",
    "Compared with other suppliers (green: above average · red: below)":
        "Diğer tedarikçilerle karşılaştırma\nyeşil: ortalamanın üstü · kırmızı: altı",
    "What drives this supplier's delay risk\nred: increases risk · green: decreases risk":
        "Bu tedarikçinin gecikme riskini belirleyenler\nkırmızı: riski artırır · yeşil: riski azaltır",
    "All suppliers": "Tüm tedarikçiler",
    "{p} above the typical price": "tipik fiyatın {p} üstünde",
    "{p} below the typical price": "tipik fiyatın {p} altında",
    "freight is {p} of order value": "navlun / sipariş tutarı: {p}",
    "{p} delivered without defects": "kusursuz teslim: {p}",
    "{p} of deliveries on time": "zamanında teslim: {p}",
    "{d} days late on average": "ortalama {d} gün gecikme",
    "delays vary by about ±{d} days": "gecikmeler yaklaşık ±{d} gün değişiyor",
    "{p} chance of a late delivery": "gecikme olasılığı: {p}",

    # ---------- tab 4: new order risk ----------
    "Estimate the delay risk of a planned order before placing it, and compare shipment modes "
    "(AI mode only).":
        "Planlanan bir siparişin gecikme riskini sipariş vermeden önce tahmin edin ve taşıma "
        "şekillerini karşılaştırın (yalnızca YZ modunda).",
    "Destination": "Varış yeri",
    "Order value": "Sipariş tutarı",
    "Lead time (days)": "Tedarik süresi (gün)",
    "Days between order and promised delivery": "Sipariş ile planlanan teslim arasındaki gün sayısı",
    "Delivery month": "Teslim ayı",
    "Predict risk": "Riski tahmin et",
    "Same order, different shipment modes": "Aynı sipariş, farklı taşıma şekilleri",
    "Predicted delay risk %": "Tahmini gecikme riski %",
    "High": "Yüksek",
    "Medium": "Orta",
    "Low": "Düşük",
    "### Predicted probability of delay: {p} ({level} risk)":
        "### Tahmini gecikme olasılığı: {p} ({level} risk)",
    "Overall average: {p}": "Genel ortalama: {p}",
    "Historical late rate of {s}: {p}": "Geçmiş gecikme oranı ({s}): {p}",
    "Lowest-risk shipment mode for this order: **{m}** ({p})":
        "Bu sipariş için en düşük riskli taşıma şekli: **{m}** ({p})",
    "Differences of one or two percentage points are within model uncertainty.":
        "Bir iki yüzde puanlık farklar modelin belirsizlik sınırları içindedir.",
    "Why this prediction?\nred: increases risk · green: decreases risk":
        "Bu tahmin neden çıktı?\nkırmızı: riski artırır · yeşil: riski azaltır",
    "Shipment-level AI prediction is not available in small-data mode. Bayesian delay risk "
    "for **{s}**: **{p}** (overall average {avg}).":
        "Az veri modunda sevkiyat düzeyinde YZ tahmini yapılamaz. **{s}** için Bayesçi "
        "gecikme riski: **{p}** (genel ortalama {avg}).",

    # ---------- model input features (explanation charts) ----------
    "Line value": "Kalem tutarı",
    "Month": "Ay",
    "Product Group": "Ürün grubu",
    "Sub Classification": "Alt sınıf",
    "Vendor INCO Term": "Teslim şekli (INCO)",
    "First Line Designation": "Birinci basamak ilaç",
}
