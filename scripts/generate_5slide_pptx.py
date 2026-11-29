"""Generate a professional 5-slide PowerPoint presentation covering the 5 key sections."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PPTX = BASE_DIR / "report" / "Practical_SEO_Assistant_Presentation.pptx"

# Color Palette
DARK_NAVY = RGBColor(26, 54, 93)      # #1A365D - Header / Accent
PRIMARY_BLUE = RGBColor(30, 136, 229) # #1E88E5 - Brand highlight
ACCENT_GREEN = RGBColor(46, 204, 113) # #2ECC71 - Success / Pass
TEXT_DARK = RGBColor(33, 37, 41)      # #212529 - Body text
TEXT_MUTED = RGBColor(108, 117, 125)  # #6C757D - Subtitles
BG_CARD = RGBColor(248, 250, 252)     # #F8FAFC - Card backgrounds
BORDER_CARD = RGBColor(226, 232, 240) # #E2E8F0 - Card borders


def create_header(slide, title_text, category_text="PRACTICAL SEO ASSISTANT"):
    """Create a unified top header bar on each slide."""
    header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(1.1))
    tf = header_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_cat = tf.paragraphs[0]
    p_cat.text = category_text.upper()
    p_cat.font.size = Pt(11)
    p_cat.font.bold = True
    p_cat.font.color.rgb = PRIMARY_BLUE

    p_title = tf.add_paragraph()
    p_title.text = title_text
    p_title.font.size = Pt(24)
    p_title.font.bold = True
    p_title.font.color.rgb = DARK_NAVY


def add_card(slide, left, top, width, height, title="", border_color=BORDER_CARD, bg_color=BG_CARD):
    """Add a structured container card."""
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.5)

    if title:
        title_box = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), width - Inches(0.4), Inches(0.4))
        tf = title_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = DARK_NAVY

    return shape


def main():
    prs = Presentation()
    # 16:9 Widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: METHODOLOGY
    # =========================================================================
    slide1 = prs.slides.add_slide(blank_layout)
    create_header(slide1, "1. System Methodology & Engineering Architecture")

    # Card 1: Dual Keyword Engine
    add_card(slide1, Inches(0.8), Inches(1.6), Inches(5.6), Inches(2.6), "A. Dual-Model Keyword Fusion Engine")
    box1 = slide1.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.2), Inches(2.0))
    tf1 = box1.text_frame
    tf1.word_wrap = True
    tf1.margin_left = tf1.margin_top = tf1.margin_right = tf1.margin_bottom = 0
    p = tf1.paragraphs[0]
    p.text = "• Dense Semantic Embeddings: KeyBERT with all-MiniLM-L6-v2 transformer model (384-dim) & MMR diversity (lambda=0.5)."
    p.font.size = Pt(11.5); p.font.color.rgb = TEXT_DARK
    p2 = tf1.add_paragraph()
    p2.text = "• Statistical Graph Extraction: YAKE (n=3) assessing casing, word position, frequency & sentence dispersion."
    p2.font.size = Pt(11.5); p2.font.color.rgb = TEXT_DARK
    p3 = tf1.add_paragraph()
    p3.text = "• Score Fusion Formula: Relevance = 0.6*KeyBERT + 0.4*YAKE with +15% Intersection Bonus for terms found by both."
    p3.font.size = Pt(11.5); p3.font.bold = True; p3.font.color.rgb = DARK_NAVY

    # Card 2: Trends Demand Modulation
    add_card(slide1, Inches(0.8), Inches(4.4), Inches(5.6), Inches(2.6), "B. Google Trends Demand & Offline Resilience")
    box2 = slide1.shapes.add_textbox(Inches(1.0), Inches(4.9), Inches(5.2), Inches(2.0))
    tf2 = box2.text_frame
    tf2.word_wrap = True
    tf2.margin_left = tf2.margin_top = tf2.margin_right = tf2.margin_bottom = 0
    p = tf2.paragraphs[0]
    p.text = "• Telemetric Demand Modulation: Final Score = 0.7*Relevance + 0.3*(Trends/100) using 12-month regional interest (IN)."
    p.font.size = Pt(11.5); p.font.color.rgb = TEXT_DARK
    p2 = tf2.add_paragraph()
    p2.text = "• Persistent JSON Cache: data/cache/trends_cache.json with exponential backoff on HTTP 429 rate limits."
    p2.font.size = Pt(11.5); p2.font.color.rgb = TEXT_DARK
    p3 = tf2.add_paragraph()
    p3.text = "• Deterministic Offline Fallback: Hash proxy ensures 100% offline availability with trend_source flag."
    p3.font.size = Pt(11.5); p3.font.color.rgb = TEXT_DARK

    # Card 3: EEAT Feature Engineering
    add_card(slide1, Inches(6.8), Inches(1.6), Inches(5.7), Inches(2.6), "C. EEAT Feature Engineering (29 Dimensions)")
    box3 = slide1.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(2.0))
    tf3 = box3.text_frame
    tf3.word_wrap = True
    tf3.margin_left = tf3.margin_top = tf3.margin_right = tf3.margin_bottom = 0
    p = tf3.paragraphs[0]
    p.text = "• Readability & Depth: Flesch Reading Ease, Grade Level, avg sentence length, word count, heading/list density."
    p.font.size = Pt(11.5); p.font.color.rgb = TEXT_DARK
    p2 = tf3.add_paragraph()
    p2.text = "• Expertise & Authority: spaCy NER entity count, technical term ratio (>8 chars), citations, external links, author credentials."
    p2.font.size = Pt(11.5); p2.font.color.rgb = TEXT_DARK
    p3 = tf3.add_paragraph()
    p3.text = "• Experience & Freshness: First-person testing signals, case studies, days since updated, and spam penalties."
    p3.font.size = Pt(11.5); p3.font.color.rgb = TEXT_DARK

    # Card 4: Four Pillar Sub-Scores & ML
    add_card(slide1, Inches(6.8), Inches(4.4), Inches(5.7), Inches(2.6), "D. Four Pillar Sub-Scores & ML Classifier")
    box4 = slide1.shapes.add_textbox(Inches(7.0), Inches(4.9), Inches(5.3), Inches(2.0))
    tf4 = box4.text_frame
    tf4.word_wrap = True
    tf4.margin_left = tf4.margin_top = tf4.margin_right = tf4.margin_bottom = 0
    p = tf4.paragraphs[0]
    p.text = "• 4 Pillars (0-100): Experience (20%), Expertise (30%), Authoritativeness (25%), Trustworthiness (25%)."
    p.font.size = Pt(11.5); p.font.color.rgb = TEXT_DARK
    p2 = tf4.add_paragraph()
    p2.text = "• Supervised ML Pipeline: StandardScaler + 4 benchmarked classifiers under stratified 5-fold cross-validation."
    p2.font.size = Pt(11.5); p2.font.color.rgb = TEXT_DARK
    p3 = tf4.add_paragraph()
    p3.text = "• Actionable Recommendations: Prioritized checklist (High/Med/Low) + AI-generated Title & Meta Description."
    p3.font.size = Pt(11.5); p3.font.color.rgb = TEXT_DARK

    # =========================================================================
    # SLIDE 2: DATASETS
    # =========================================================================
    slide2 = prs.slides.add_slide(blank_layout)
    create_header(slide2, "2. Datasets & Ecological Noise Modeling")

    # Card 1: Primary Training Dataset
    add_card(slide2, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.4), "A. EEAT Quality Dataset (700 Samples)")
    box_d1 = slide2.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.2), Inches(4.7))
    tfd1 = box_d1.text_frame
    tfd1.word_wrap = True
    tfd1.margin_left = tfd1.margin_top = tfd1.margin_right = tfd1.margin_bottom = 0
    
    p = tfd1.paragraphs[0]
    p.text = "Balanced Ground Truth for Supervised Classification:"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = DARK_NAVY
    
    items_d1 = [
        "• Total Volume: 700 labeled rows across 29 numerical features.",
        "• Class Balance: 365 High Quality (52.1%) vs 335 Low Quality (47.9%).",
        "• Real Scrapes (10 Samples): Extracted from featured Wikipedia articles (AI, Deep Learning, Quantum Computing, CRISPR, James Webb Telescope) with complete HTML DOM metadata saved to data/raw/.",
        "• Synthetic Domain Corpus (690 Samples): Academic templates (Clinical Oncology, Distributed Systems, Grid Energy, Genomics) vs Low-Quality templates (miracle diet cures, thin affiliate door pages, clickbait gossip).",
        "• Gaussian Feature Noise (std=0.05): Perturbs continuous metrics to reflect natural human author variation.",
        "• 8% Label Noise: Simulates real-world annotator disagreement and prevents artificial 100% test accuracy.",
        "• Source Column: Transparently tracks real vs synthetic provenance."
    ]
    for it in items_d1:
        p_it = tfd1.add_paragraph()
        p_it.text = it
        p_it.font.size = Pt(11); p_it.font.color.rgb = TEXT_DARK

    # Card 2: Benchmark Dataset
    add_card(slide2, Inches(6.8), Inches(1.6), Inches(5.7), Inches(2.6), "B. Inspec Keyphrase Benchmark Corpus")
    box_d2 = slide2.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(2.0))
    tfd2 = box_d2.text_frame
    tfd2.word_wrap = True
    tfd2.margin_left = tfd2.margin_top = tfd2.margin_right = tfd2.margin_bottom = 0
    p = tfd2.paragraphs[0]
    p.text = "• Academic Gold Standard: Scientific abstracts from computer science & physics annotated with human indexer keyphrases."
    p.font.size = Pt(11.5); p.font.color.rgb = TEXT_DARK
    p2 = tfd2.add_paragraph()
    p2.text = "• Hugging Face Hub: midas/inspec with built-in curated offline fallback sample in scripts/evaluate_keywords.py."
    p2.font.size = Pt(11.5); p2.font.color.rgb = TEXT_DARK
    p3 = tfd2.add_paragraph()
    p3.text = "• Objective: Benchmark Precision@k, Recall@k, and F1@k (k=5, 10) with Porter-stemmed exact and subphrase matching."
    p3.font.size = Pt(11.5); p3.font.color.rgb = TEXT_DARK

    # Card 3: Google Trends Telemetry
    add_card(slide2, Inches(6.8), Inches(4.4), Inches(5.7), Inches(2.6), "C. Search Demand Telemetry & Caching")
    box_d3 = slide2.shapes.add_textbox(Inches(7.0), Inches(4.9), Inches(5.3), Inches(2.0))
    tfd3 = box_d3.text_frame
    tfd3.word_wrap = True
    tfd3.margin_left = tfd3.margin_top = tfd3.margin_right = tfd3.margin_bottom = 0
    p = tfd3.paragraphs[0]
    p.text = "• Telemetric Search Data: 12-month normalized search interest (0-100 scale) for candidate queries from Google Trends."
    p.font.size = Pt(11.5); p.font.color.rgb = TEXT_DARK
    p2 = tfd3.add_paragraph()
    p2.text = "• Persistent Local Cache: data/cache/trends_cache.json prevents repeated rate-limiting across session runs."
    p2.font.size = Pt(11.5); p2.font.color.rgb = TEXT_DARK
    p3 = tfd3.add_paragraph()
    p3.text = "• Deterministic SHA-256 Proxy: Guarantees offline capability when disconnected from internet."
    p3.font.size = Pt(11.5); p3.font.color.rgb = TEXT_DARK

    # =========================================================================
    # SLIDE 3: RESULTS
    # =========================================================================
    slide3 = prs.slides.add_slide(blank_layout)
    create_header(slide3, "3. Empirical Results & Validation")

    # Table of Model Comparison
    table_shape = slide3.shapes.add_table(5, 7, Inches(0.8), Inches(1.6), Inches(11.7), Inches(2.2))
    table = table_shape.table
    table.columns[0].width = Inches(2.7)
    for c in range(1, 7):
        table.columns[c].width = Inches(1.5)

    headers = ["Model Architecture", "CV Acc", "CV F1", "Test Acc", "Precision", "Recall", "Test F1"]
    for i, h in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = h
        cell.fill.solid(); cell.fill.fore_color.rgb = DARK_NAVY
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = RGBColor(255, 255, 255)

    row_data = [
        ["Logistic Regression (Tuned)", "0.9214", "0.9230", "94.29%", "93.33%", "95.89%", "94.59%"],
        ["Random Forest", "0.9214", "0.9230", "94.29%", "93.33%", "95.89%", "94.59%"],
        ["Support Vector Machine (RBF)", "0.9214", "0.9230", "94.29%", "93.33%", "95.89%", "94.59%"],
        ["Gradient Boosting", "0.9054", "0.9082", "93.57%", "93.24%", "94.52%", "93.88%"],
    ]
    for row_idx, r in enumerate(row_data, 1):
        for col_idx, val in enumerate(r):
            cell = table.cell(row_idx, col_idx)
            cell.text = val
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(240, 244, 248) if row_idx == 1 else RGBColor(255, 255, 255)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(10.5)
                p.font.bold = (row_idx == 1)
                p.font.color.rgb = DARK_NAVY if row_idx == 1 else TEXT_DARK

    # Card 1: Key ML Insights
    add_card(slide3, Inches(0.8), Inches(4.0), Inches(5.6), Inches(3.0), "A. Quality Classification Highlights")
    box_r1 = slide3.shapes.add_textbox(Inches(1.0), Inches(4.5), Inches(5.2), Inches(2.4))
    tfr1 = box_r1.text_frame
    tfr1.word_wrap = True
    tfr1.margin_left = tfr1.margin_top = tfr1.margin_right = tfr1.margin_bottom = 0
    p = tfr1.paragraphs[0]
    p.text = "• Top Model: Tuned Logistic Regression (C=0.1, lbfgs) achieves 94.29% accuracy, 94.59% F1, and 0.9364 ROC-AUC."
    p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = DARK_NAVY
    p2 = tfr1.add_paragraph()
    p2.text = "• Confusion Matrix: 70 True Positives, 62 True Negatives, only 5 False Positives and 3 False Negatives (140 test samples)."
    p2.font.size = Pt(11); p2.font.color.rgb = TEXT_DARK
    p3 = tfr1.add_paragraph()
    p3.text = "• Top Predictive Signals: Citations, references section, and word count provide strongest positive signals; clickbait & keyword stuffing drive negative penalties."
    p3.font.size = Pt(11); p3.font.color.rgb = TEXT_DARK
    p4 = tfr1.add_paragraph()
    p4.text = "• Test Suite: 9/9 automated pytest tests pass with 100% success rate."
    p4.font.size = Pt(11); p4.font.color.rgb = ACCENT_GREEN

    # Card 2: Keyword Benchmark
    add_card(slide3, Inches(6.8), Inches(4.0), Inches(5.7), Inches(3.0), "B. Inspec Keyword Extraction Benchmark")
    box_r2 = slide3.shapes.add_textbox(Inches(7.0), Inches(4.5), Inches(5.3), Inches(2.4))
    tfr2 = box_r2.text_frame
    tfr2.word_wrap = True
    tfr2.margin_left = tfr2.margin_top = tfr2.margin_right = tfr2.margin_bottom = 0
    p = tfr2.paragraphs[0]
    p.text = "Evaluated on Inspec Corpus (Stemmed Exact Match):"
    p.font.size = Pt(11); p.font.bold = True; p.font.color.rgb = DARK_NAVY
    p2 = tfr2.add_paragraph()
    p2.text = "• KeyBERT Alone: P@5=0.540, R@5=0.434, F1@5=0.479 | F1@10=0.490"
    p2.font.size = Pt(11); p2.font.color.rgb = TEXT_DARK
    p3 = tfr2.add_paragraph()
    p3.text = "• YAKE Alone: P@5=0.440, R@5=0.365, F1@5=0.397 | F1@10=0.383"
    p3.font.size = Pt(11); p3.font.color.rgb = TEXT_DARK
    p4 = tfr2.add_paragraph()
    p4.text = "• Combined Method: P@5=0.560, R@5=0.449, F1@5=0.496 | F1@10=0.512"
    p4.font.size = Pt(11.5); p4.font.bold = True; p4.font.color.rgb = PRIMARY_BLUE
    p5 = tfr2.add_paragraph()
    p5.text = "• Fusion Advantage: Combined approach delivers +4.5% F1 gain over KeyBERT and +33.9% gain over YAKE."
    p5.font.size = Pt(11); p5.font.color.rgb = TEXT_DARK

    # =========================================================================
    # SLIDE 4: GITHUB LINK
    # =========================================================================
    slide4 = prs.slides.add_slide(blank_layout)
    create_header(slide4, "4. Open-Source GitHub Repository & Reproduction")

    # Big Link Banner Card
    add_card(slide4, Inches(0.8), Inches(1.6), Inches(11.7), Inches(1.5), "Official Project Repository", bg_color=RGBColor(240, 247, 255), border_color=PRIMARY_BLUE)
    box_git = slide4.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(11.3), Inches(0.8))
    tf_git = box_git.text_frame
    tf_git.word_wrap = True
    tf_git.margin_left = tf_git.margin_top = tf_git.margin_right = tf_git.margin_bottom = 0
    p = tf_git.paragraphs[0]
    p.text = "https://github.com/Mahekl01/practical-seo-assistant"
    p.font.size = Pt(20); p.font.bold = True; p.font.color.rgb = PRIMARY_BLUE
    p2 = tf_git.add_paragraph()
    p2.text = "Public GitHub Repository | User Profile: Mahekl01 | Initial Commit: a2fa7d9 (38 files, 10,660+ lines)"
    p2.font.size = Pt(11); p2.font.color.rgb = TEXT_MUTED

    # Card 1: Repository Structure
    add_card(slide4, Inches(0.8), Inches(3.3), Inches(5.6), Inches(3.7), "A. Repository Structure")
    box_g1 = slide4.shapes.add_textbox(Inches(1.0), Inches(3.8), Inches(5.2), Inches(3.0))
    tfg1 = box_g1.text_frame
    tfg1.word_wrap = True
    tfg1.margin_left = tfg1.margin_top = tfg1.margin_right = tfg1.margin_bottom = 0
    struct_lines = [
        "seo_assistant/",
        "  ├── app.py                      (Streamlit Interactive GUI)",
        "  ├── src/                        (Core Modules)",
        "  │   ├── preprocess.py, fetcher.py, keywords.py",
        "  │   ├── trends.py, eeat_features.py, eeat_model.py",
        "  │   ├── suggestions.py, pipeline.py",
        "  ├── scripts/                    (Pipelines & Benchmarks)",
        "  │   ├── build_dataset.py, generate_synthetic_data.py",
        "  │   ├── train_model.py, evaluate_keywords.py",
        "  ├── models/                     (eeat_model.joblib)",
        "  ├── results/                    (Plots, Confusion Matrix, CSVs)",
        "  ├── report/                     (PROJECT_REPORT.md, PPT)",
        "  └── tests/                      (test_pipeline.py)"
    ]
    for idx, l in enumerate(struct_lines):
        p = tfg1.paragraphs[0] if idx == 0 else tfg1.add_paragraph()
        p.text = l
        p.font.size = Pt(9.5)
        p.font.name = "Consolas"
        p.font.color.rgb = TEXT_DARK

    # Card 2: Reproduction Commands
    add_card(slide4, Inches(6.8), Inches(3.3), Inches(5.7), Inches(3.7), "B. Quickstart & Examiner Execution")
    box_g2 = slide4.shapes.add_textbox(Inches(7.0), Inches(3.8), Inches(5.3), Inches(3.0))
    tfg2 = box_g2.text_frame
    tfg2.word_wrap = True
    tfg2.margin_left = tfg2.margin_top = tfg2.margin_right = tfg2.margin_bottom = 0
    
    commands = [
        "# 1. Clone repository from GitHub",
        "git clone https://github.com/Mahekl01/practical-seo-assistant.git",
        "cd practical-seo-assistant",
        "",
        "# 2. Install dependencies & spaCy language model",
        "pip install -r requirements.txt",
        "python -m spacy download en_core_web_sm",
        "",
        "# 3. Run automated test suite (all 9 pass in ~12s)",
        "python -m pytest tests/test_pipeline.py -v",
        "",
        "# 4. Launch interactive Streamlit GUI",
        "streamlit run app.py"
    ]
    for idx, c in enumerate(commands):
        p = tfg2.paragraphs[0] if idx == 0 else tfg2.add_paragraph()
        p.text = c
        p.font.size = Pt(10)
        p.font.name = "Consolas"
        p.font.color.rgb = PRIMARY_BLUE if c.startswith("#") else TEXT_DARK
        p.font.bold = c.startswith("#")

    # =========================================================================
    # SLIDE 5: DEMONSTRATION
    # =========================================================================
    slide5 = prs.slides.add_slide(blank_layout)
    create_header(slide5, "5. Live System Demonstration & Examiner Walkthrough")

    # Card 1: Demo Scenarios
    add_card(slide5, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.4), "A. 1-Click Comparative Live Scenarios")
    box_demo1 = slide5.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.2), Inches(4.7))
    tfd1 = box_demo1.text_frame
    tfd1.word_wrap = True
    tfd1.margin_left = tfd1.margin_top = tfd1.margin_right = tfd1.margin_bottom = 0

    p = tfd1.paragraphs[0]
    p.text = "Built-in 1-Click Instant Evaluator Test Cases:"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = DARK_NAVY

    demo_bullets = [
        "• Scenario A: High-Quality Academic Article",
        "  - Click 'High Quality' button in sidebar.",
        "  - Loads oncology research with verified author byline, NEJM citations, RECIST clinical stats.",
        "  - Verdict: High Quality (94%+ ML confidence).",
        "  - Overall Score: 80-85/100 in green zone.",
        "  - Balanced 4-pillar diamond radar chart.",
        "",
        "• Scenario B: Low-Quality Clickbait Spam",
        "  - Click 'Clickbait' button in sidebar.",
        "  - Loads sensationalist miracle diet cure with repeated keto spam words & zero author/citations.",
        "  - Verdict: Low Quality (98%+ ML confidence).",
        "  - Overall Score: <35/100 in red zone.",
        "  - Suggestions: Flags keyword stuffing (6.2%) & clickbait phrases as High Priority issues.",
        "",
        "• Scenario C: Live URL Ingestion",
        "  - Input live URL (e.g. Wikipedia AI page).",
        "  - Executes Trafilatura body fetch & full audit in ~3s."
    ]
    for it in demo_bullets:
        p_it = tfd1.add_paragraph()
        p_it.text = it
        p_it.font.size = Pt(10.5)
        p_it.font.bold = it.startswith("•")
        p_it.font.color.rgb = DARK_NAVY if it.startswith("•") else TEXT_DARK

    # Card 2: Interactive Tabs Breakdown
    add_card(slide5, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.4), "B. Interactive Streamlit Dashboard Tabs")
    box_demo2 = slide5.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(4.7))
    tfd2 = box_demo2.text_frame
    tfd2.word_wrap = True
    tfd2.margin_left = tfd2.margin_top = tfd2.margin_right = tfd2.margin_bottom = 0

    p = tfd2.paragraphs[0]
    p.text = "Comprehensive 6-Tab Decision-Support GUI:"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = DARK_NAVY

    tabs_bullets = [
        "1. Overview Tab:",
        "   - Plotly gauge (0-100), ML verdict banner, and 4-pillar radar chart (Experience, Expertise, Authority, Trust).",
        "2. Keywords & Trends Tab:",
        "   - Top recommended keywords table, horizontal score bar chart, and Strategic Matrix (Relevance vs Trend Demand).",
        "   - AI-Generated SEO Title Tag & Meta Description.",
        "3. EEAT Details Tab:",
        "   - Tabular audit matrix of all 29 features with Pass/Attention/Fail icons against editorial benchmarks.",
        "4. Actionable Suggestions Tab:",
        "   - Prioritized checklist (High/Medium/Low) with concrete editorial remediation guidance.",
        "5. Model Performance Tab:",
        "   - Live model comparison table, confusion matrix, ROC curves, and top 15 Gini feature importances.",
        "6. Export & About Tab:",
        "   - 1-click Download Full Analysis (JSON) & Download Keywords (CSV) for professional SEO audits."
    ]
    for it in tabs_bullets:
        p_it = tfd2.add_paragraph()
        p_it.text = it
        p_it.font.size = Pt(10)
        p_it.font.bold = it.endswith(":")
        p_it.font.color.rgb = PRIMARY_BLUE if it.endswith(":") else TEXT_DARK

    # Save presentation
    prs.save(str(OUTPUT_PPTX))
    print(f"Successfully generated 5-slide presentation: {OUTPUT_PPTX}")


if __name__ == "__main__":
    main()
