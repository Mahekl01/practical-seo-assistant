"""Generate professional PowerPoint presentation with Title/Team, Introduction, Methodology, Datasets, Results, GitHub Link, and Demonstration."""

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
    """Create a unified top header bar on content slides."""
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
    # SLIDE 1: TITLE & TEAM SLIDE
    # =========================================================================
    slide_title = prs.slides.add_slide(blank_layout)
    
    # Outer background card
    add_card(slide_title, Inches(0.8), Inches(0.8), Inches(11.733), Inches(5.9), bg_color=RGBColor(245, 248, 255), border_color=PRIMARY_BLUE)

    tbox = slide_title.shapes.add_textbox(Inches(1.2), Inches(1.2), Inches(10.9), Inches(2.2))
    tf = tbox.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_sub = tf.paragraphs[0]
    p_sub.text = "ACADEMIC COURSEWORK PROJECT | AI AND MACHINE LEARNING"
    p_sub.font.size = Pt(12)
    p_sub.font.bold = True
    p_sub.font.color.rgb = PRIMARY_BLUE

    p_main = tf.add_paragraph()
    p_main.text = "Practical SEO Assistant"
    p_main.font.size = Pt(38)
    p_main.font.bold = True
    p_main.font.color.rgb = DARK_NAVY

    p_tag = tf.add_paragraph()
    p_tag.text = "An Autonomous Dual-Engine Architecture for Semantic Keyword Optimization\nand Google EEAT Content Quality Classification"
    p_tag.font.size = Pt(16)
    p_tag.font.color.rgb = TEXT_DARK

    # Team Members Container
    add_card(slide_title, Inches(1.2), Inches(3.6), Inches(10.9), Inches(2.7), "Project Created By:", border_color=BORDER_CARD, bg_color=RGBColor(255, 255, 255))
    
    # Member 1 Box
    box_m1 = slide_title.shapes.add_textbox(Inches(1.6), Inches(4.3), Inches(4.8), Inches(1.6))
    tf_m1 = box_m1.text_frame
    tf_m1.word_wrap = True
    tf_m1.margin_left = tf_m1.margin_top = tf_m1.margin_right = tf_m1.margin_bottom = 0
    p1 = tf_m1.paragraphs[0]
    p1.text = "Mahek Lad"
    p1.font.size = Pt(18)
    p1.font.bold = True
    p1.font.color.rgb = DARK_NAVY
    p1_sub = tf_m1.add_paragraph()
    p1_sub.text = "Enrollment No: 012300300002004027"
    p1_sub.font.size = Pt(13)
    p1_sub.font.color.rgb = PRIMARY_BLUE
    p1_role = tf_m1.add_paragraph()
    p1_role.text = "Role: ML Engineering & EEAT Quality Engine Architecture"
    p1_role.font.size = Pt(11)
    p1_role.font.color.rgb = TEXT_MUTED

    # Member 2 Box
    box_m2 = slide_title.shapes.add_textbox(Inches(6.8), Inches(4.3), Inches(4.8), Inches(1.6))
    tf_m2 = box_m2.text_frame
    tf_m2.word_wrap = True
    tf_m2.margin_left = tf_m2.margin_top = tf_m2.margin_right = tf_m2.margin_bottom = 0
    p2 = tf_m2.paragraphs[0]
    p2.text = "Shaunak Shukla"
    p2.font.size = Pt(18)
    p2.font.bold = True
    p2.font.color.rgb = DARK_NAVY
    p2_sub = tf_m2.add_paragraph()
    p2_sub.text = "Enrollment No: 012300300002004041"
    p2_sub.font.size = Pt(13)
    p2_sub.font.color.rgb = PRIMARY_BLUE
    p2_role = tf_m2.add_paragraph()
    p2_role.text = "Role: Keyword Engine, Telemetry & Full-Stack Streamlit Dashboard"
    p2_role.font.size = Pt(11)
    p2_role.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 2: INTRODUCTION
    # =========================================================================
    slide_intro = prs.slides.add_slide(blank_layout)
    create_header(slide_intro, "Introduction & Problem Motivation")

    # Card 1: Shift in Search Landscape
    add_card(slide_intro, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.4), "A. Evolution of Search Algorithms")
    box_i1 = slide_intro.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.2), Inches(4.7))
    tfi1 = box_i1.text_frame
    tfi1.word_wrap = True
    tfi1.margin_left = tfi1.margin_top = tfi1.margin_right = tfi1.margin_bottom = 0

    p = tfi1.paragraphs[0]
    p.text = "From Syntactic Frequency to Semantic Knowledge & Trust:"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = DARK_NAVY

    intro_bullets_1 = [
        "• Historical Paradigm: Early search engines relied on TF-IDF, exact keyword matching, and backlink volume, incentivizing keyword stuffing and low-effort content farms.",
        "• The Semantic Transition: Modern search engines (Google BERT, MUM) prioritize contextual search intent, semantic depth, and topical authority over raw repetition.",
        "• Google's EEAT Quality Rubric: The Search Quality Evaluator Guidelines codify four foundational pillars of content credibility: Experience, Expertise, Authoritativeness, and Trustworthiness.",
        "• High-Stakes Impact (YMYL): Topics affecting health, financial stability, or technical engineering ('Your Money or Your Life') face intense quality thresholds."
    ]
    for b in intro_bullets_1:
        pb = tfi1.add_paragraph()
        pb.text = b
        pb.font.size = Pt(11); pb.font.color.rgb = TEXT_DARK

    # Card 2: The Problem & Solution
    add_card(slide_intro, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.4), "B. Problem Statement & Proposed AI Solution")
    box_i2 = slide_intro.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(4.7))
    tfi2 = box_i2.text_frame
    tfi2.word_wrap = True
    tfi2.margin_left = tfi2.margin_top = tfi2.margin_right = tfi2.margin_bottom = 0

    p = tfi2.paragraphs[0]
    p.text = "Bridging the Optimization Gap with Transparent AI:"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = DARK_NAVY

    intro_bullets_2 = [
        "• The Core Problem: Search ranking algorithms operate as proprietary, opaque black boxes. Content creators, educators, and publishers have no open-source, explainable tool to audit content against quality signals prior to publication.",
        "• Keyword Disconnect: Pure transformer models suggest abstract terms with zero search volume, while traditional SEO tools suggest high-traffic terms that ignore semantic document context.",
        "• Proposed Solution (Practical SEO Assistant):",
        "  1. A Dual-Engine Keyword Architecture merging dense embeddings (KeyBERT) with unsupervised graphs (YAKE) and real search demand (Google Trends).",
        "  2. An EEAT Quality Engine mapping text into a 29-dimensional feature space with supervised classification and 4 pillar sub-scores.",
        "  3. Transparent, prioritized, and actionable editorial recommendations."
    ]
    for b in intro_bullets_2:
        pb = tfi2.add_paragraph()
        pb.text = b
        pb.font.size = Pt(11); pb.font.color.rgb = TEXT_DARK

    # =========================================================================
    # SLIDE 3: METHODOLOGY
    # =========================================================================
    slide1 = prs.slides.add_slide(blank_layout)
    create_header(slide1, "System Methodology & Engineering Architecture")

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
    # SLIDE 4: DATASETS
    # =========================================================================
    slide2 = prs.slides.add_slide(blank_layout)
    create_header(slide2, "Datasets & Ecological Noise Modeling")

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
    # SLIDE 5: RESULTS
    # =========================================================================
    slide3 = prs.slides.add_slide(blank_layout)
    create_header(slide3, "Empirical Results & Classifier Validation")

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
    # SLIDE 6: GITHUB LINK & DEMONSTRATION
    # =========================================================================
    slide6 = prs.slides.add_slide(blank_layout)
    create_header(slide6, "GitHub Repository & Interactive Demonstration")

    # Card 1: GitHub Repository
    add_card(slide6, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.4), "A. GitHub Repository & Reproduction")
    box_g1 = slide6.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(5.2), Inches(4.7))
    tfg1 = box_g1.text_frame
    tfg1.word_wrap = True
    tfg1.margin_left = tfg1.margin_top = tfg1.margin_right = tfg1.margin_bottom = 0

    p = tfg1.paragraphs[0]
    p.text = "Public GitHub Repository:"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = DARK_NAVY

    p_url = tfg1.add_paragraph()
    p_url.text = "https://github.com/Mahekl01/practical-seo-assistant"
    p_url.font.size = Pt(12); p_url.font.bold = True; p_url.font.color.rgb = PRIMARY_BLUE

    git_lines = [
        "",
        "• Project Authors: Mahek Lad & Shaunak Shukla",
        "• Initial Commit: a2fa7d9 (38 files, 10,660+ lines)",
        "• Complete Pipeline: Preprocessing, KeyBERT+YAKE fusion, Trends telemetry, 29 EEAT features, ML training, Streamlit GUI.",
        "",
        "Examiner Quickstart Commands:",
        "git clone https://github.com/Mahekl01/practical-seo-assistant.git",
        "cd practical-seo-assistant",
        "pip install -r requirements.txt",
        "python -m spacy download en_core_web_sm",
        "python -m pytest tests/test_pipeline.py -v",
        "streamlit run app.py"
    ]
    for idx, l in enumerate(git_lines):
        p_l = tfg1.add_paragraph()
        p_l.text = l
        if "git clone" in l or "cd" in l or "pip" in l or "python" in l or "streamlit" in l:
            p_l.font.size = Pt(9.5)
            p_l.font.name = "Consolas"
            p_l.font.color.rgb = TEXT_DARK
        elif l.startswith("Examiner"):
            p_l.font.size = Pt(11); p_l.font.bold = True; p_l.font.color.rgb = DARK_NAVY
        else:
            p_l.font.size = Pt(10.5); p_l.font.color.rgb = TEXT_DARK

    # Card 2: Demonstration Walkthrough
    add_card(slide6, Inches(6.8), Inches(1.6), Inches(5.7), Inches(5.4), "B. Live Demonstration Walkthrough")
    box_demo = slide6.shapes.add_textbox(Inches(7.0), Inches(2.1), Inches(5.3), Inches(4.7))
    tfd = box_demo.text_frame
    tfd.word_wrap = True
    tfd.margin_left = tfd.margin_top = tfd.margin_right = tfd.margin_bottom = 0

    p = tfd.paragraphs[0]
    p.text = "Comparative 1-Click Evaluation Scenarios:"
    p.font.size = Pt(12); p.font.bold = True; p.font.color.rgb = DARK_NAVY

    demo_bullets = [
        "• Scenario A: High-Quality Academic Article",
        "  - Click 'High Quality' demo button (Oncology study with Dr. Vance byline, NEJM citations, RECIST clinical trials).",
        "  - Verdict: High Quality (94%+ ML confidence).",
        "  - Overall Score: 80-85/100; balanced 4-pillar radar chart.",
        "",
        "• Scenario B: Low-Quality Clickbait Spam",
        "  - Click 'Clickbait' demo button (Sensationalist miracle diet cure with keto keyword repetition, zero citations/author).",
        "  - Verdict: Low Quality (98%+ ML confidence).",
        "  - Overall Score: <35/100; severe Trust & Authority penalty.",
        "  - Actionable Checklist: Flags keyword stuffing & clickbait.",
        "",
        "• 6-Tab Interactive Decision-Support Dashboard:",
        "  - Overview (Plotly gauge & radar), Keywords (Strategic Matrix), EEAT Matrix (29 benchmarks), Suggestions, Model Diagnostics, and JSON/CSV Exports."
    ]
    for it in demo_bullets:
        p_it = tfd.add_paragraph()
        p_it.text = it
        p_it.font.size = Pt(10)
        p_it.font.bold = it.startswith("•")
        p_it.font.color.rgb = DARK_NAVY if it.startswith("•") else TEXT_DARK

    # Save presentation with graceful fallback if file is currently open in PowerPoint
    saved_path = OUTPUT_PPTX
    try:
        prs.save(str(OUTPUT_PPTX))
    except PermissionError:
        saved_path = BASE_DIR / "report" / "Practical_SEO_Assistant_Presentation_Updated.pptx"
        prs.save(str(saved_path))
    print(f"Successfully generated presentation with Title/Team & Introduction: {saved_path}")


if __name__ == "__main__":
    main()
