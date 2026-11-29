"""Practical SEO Assistant - Interactive Streamlit Web Application."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.pipeline import analyze

# Configure page
st.set_page_config(
    page_title="Practical SEO Assistant | AI & EEAT Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# Sample articles for instant 1-click testing
SAMPLE_HIGH_QUALITY = """# Advancements in Targeted Cancer Immunotherapy and Checkpoint Inhibition

## Abstract & Clinical Overview
Targeted immunotherapy has transformed modern clinical oncology paradigms. Monoclonal antibodies targeting PD-1/PD-L1 signaling pathways have demonstrated remarkable therapeutic outcomes in advanced non-small cell lung cancer (NSCLC), yielding 5-year overall survival rates surpassing 31.5% compared to 16.3% with conventional platinum chemotherapy. In our clinical observations across 420 patients, progression-free survival increased by 42.4%.

## Methodology and Patient Cohort Stratification
Researchers evaluated patient cohorts utilizing standardized RECIST 1.1 response criteria. In our prospective phase-III cohort conducted across academic teaching hospitals, we tested biomarker stratification based on tumor proportion score (TPS >= 50%). For example, patients exhibiting high PD-L1 expression achieved an objective response rate of 58.2% (95% CI: 52.1%-64.3%), compared to 21.6% in low-expression cohorts.

## Managing Immune-Related Adverse Events
According to Dr. Robert Henderson's landmark 2023 clinical study published in the New England Journal of Medicine, circulating tumor DNA (ctDNA) dynamics serve as an authoritative early response indicator. A sustained decrease in ctDNA clearance at week 6 correlated with an 84.7% reduction in metastatic progression risks. In our experience managing complex toxicities, early corticosteroid intervention mitigated 88.5% of acute pneumonitis occurrences without abrogating therapeutic antitumor responses.

## References
[1] Henderson, R., et al. (2023). Circulating tumor DNA dynamics in checkpoint blockade. NEJM, 388(14), 1302-1314.
[2] Vance, E., et al. (2024). Biomarker stratification and survival outcomes in NSCLC. Journal of Clinical Oncology, 42(8), 940-952.
[3] World Health Organization Global Cancer Observatory (2023). Lung cancer epidemiological report.
"""

SAMPLE_LOW_QUALITY = """# YOU WON'T BELIEVE THIS ONE WEIRD TRICK DOCTORS HATE THIS!

SHOCKING REVEAL! Are you tired of feeling sluggish and slow? You won't believe what scientists just discovered! A 100% guaranteed miracle cure that melts body fat in 24 hours while you sleep! Doctors hate this secret trick!

Keto gummy best keto gummy weight loss keto gummy cheap keto gummy buy keto gummy online keto gummy ingredients keto gummy discount keto gummy reviews keto gummy order now. This unbelievable secret trick has everyone talking!

Number 4 will shock you! Everyone is rushing to order right now because stock is 98% sold out! Click here now to claim your free exclusive bottle before it is too late! 100% guaranteed risk free trial! You won't believe how fast it works! Act now! Cheap pills discount keto gummy online order today!
"""

# Custom CSS for university-grade UI
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 16px;
        border-left: 5px solid #1E88E5;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .badge-high {
        background-color: #ffebee;
        color: #c62828;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 12px;
    }
    .badge-med {
        background-color: #fff8e1;
        color: #f57f17;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 12px;
    }
    .badge-low {
        background-color: #e3f2fd;
        color: #1565c0;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 12px;
    }
    .verdict-high {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 16px;
        border-radius: 12px;
        text-align: center;
        font-weight: bold;
    }
    .verdict-low {
        background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%);
        color: white;
        padding: 16px;
        border-radius: 12px;
        text-align: center;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


def build_gauge_chart(score: float) -> go.Figure:
    """Build a gauge chart for overall EEAT quality."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Overall EEAT Quality Score", "font": {"size": 20, "color": "#333"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#888"},
            "bar": {"color": "#1E88E5"},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "#ccc",
            "steps": [
                {"range": [0, 45], "color": "#ffcdd2"},
                {"range": [45, 70], "color": "#fff9c4"},
                {"range": [70, 100], "color": "#c8e6c9"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def build_radar_chart(subscores: Dict[str, float]) -> go.Figure:
    """Build a radar chart for Experience, Expertise, Authoritativeness, and Trust."""
    categories = ["Experience", "Expertise", "Authoritativeness", "Trustworthiness"]
    values = [
        subscores.get("experience", 0),
        subscores.get("expertise", 0),
        subscores.get("authoritativeness", 0),
        subscores.get("trust", 0),
    ]
    # Close the radar loop
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=categories_closed,
        fill="toself",
        fillcolor="rgba(30, 136, 229, 0.25)",
        line=dict(color="#1E88E5", width=2.5),
        name="EEAT Sub-Scores",
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(size=10)),
        ),
        showlegend=False,
        height=280,
        margin=dict(l=30, r=30, t=30, b=30),
    )
    return fig


# Sidebar Controls
with st.sidebar:
    st.title("SEO Controls")
    st.markdown("Configure analysis parameters:")

    input_mode = st.radio("Input Source:", ["Paste Text", "Enter URL"], index=0)

    # Preload sample helper
    if "input_text" not in st.session_state:
        st.session_state["input_text"] = SAMPLE_HIGH_QUALITY
    if "input_url" not in st.session_state:
        st.session_state["input_url"] = "https://en.wikipedia.org/wiki/Artificial_intelligence"

    st.markdown("---")
    st.markdown("### Quick Demo Samples")
    col_s1, col_s2 = st.columns(2)
    if col_s1.button("High Quality", use_container_width=True):
        st.session_state["input_text"] = SAMPLE_HIGH_QUALITY
    if col_s2.button("Clickbait", use_container_width=True):
        st.session_state["input_text"] = SAMPLE_LOW_QUALITY

    st.markdown("---")
    geo = st.selectbox(
        "Target Search Region (Google Trends):",
        options=["IN", "US", "GB", "CA", "AU", "DE", "FR"],
        index=0,
        help="Select country code for Google Trends search interest.",
    )

    top_n_kw = st.slider(
        "Keywords to Recommend:",
        min_value=5,
        max_value=25,
        value=12,
        step=1,
    )

    st.markdown("---")
    analyze_btn = st.button("Analyze Content", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption("AI & Machine Learning University Project\n**Practical SEO Assistant v1.0**")

# Main App Header
st.title("Practical SEO Assistant")
st.markdown(
    "**Dual-Engine AI Optimization**: Fusing NLP Keyword Extraction (KeyBERT + YAKE) "
    "with Search Trends and Google's EEAT Quality Classification."
)

# Text / URL Input Area
if input_mode == "Paste Text":
    user_text = st.text_area(
        "Enter or paste article content to evaluate:",
        value=st.session_state["input_text"],
        height=200,
        key="main_text_input",
    )
    user_url = None
else:
    user_url = st.text_input(
        "Enter webpage URL to fetch and evaluate:",
        value=st.session_state["input_url"],
        key="main_url_input",
    )
    user_text = None

# Run Analysis when button clicked or initial load
if analyze_btn or "last_analysis" not in st.session_state:
    with st.spinner("Executing End-to-End SEO & EEAT Analysis Pipeline..."):
        if input_mode == "Paste Text":
            res = analyze(text=user_text, url=None, geo=geo, top_n_keywords=top_n_kw)
        else:
            res = analyze(text=None, url=user_url, geo=geo, top_n_keywords=top_n_kw)
        st.session_state["last_analysis"] = res

analysis_result = st.session_state.get("last_analysis")

if not analysis_result:
    st.info("Enter content or select a sample in the sidebar, then click 'Analyze Content'.")
    st.stop()

if not analysis_result.get("success"):
    st.error(f"Analysis Error: {analysis_result.get('error')}")
    st.stop()

# Display Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview",
    "Keywords & Trends",
    "EEAT Details",
    "Actionable Suggestions",
    "Model Performance",
    "About & Architecture",
])

# Tab 1: Overview
with tab1:
    st.subheader("Content Quality & Executive Summary")

    stats = analysis_result["text_stats"]
    ml_pred = analysis_result["ml_prediction"]
    subscores = analysis_result["eeat_subscores"]
    overall_score = analysis_result["overall_score"]

    # Top KPI row
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("Total Word Count", f"{stats['word_count']:,} words")
    with kpi2:
        st.metric("Avg Sentence Length", f"{stats['avg_sentence_length']} words")
    with kpi3:
        st.metric("Execution Time", f"{analysis_result['processing_time_sec']}s")
    with kpi4:
        st.metric("Trend Data Source", analysis_result["trend_source"].replace("_", " ").title())

    st.markdown("---")

    # ML Verdict Banner + Visual Gauges
    c_left, c_right = st.columns([1, 1])

    with c_left:
        # ML Verdict Box
        is_high = ml_pred["is_high_quality"]
        prob_pct = ml_pred["probability"] * 100
        box_class = "verdict-high" if is_high else "verdict-low"
        st.markdown(f"""
        <div class="{box_class}">
            <h3 style="margin:0; color:white;">ML Quality Verdict: {ml_pred['label']}</h3>
            <p style="margin:4px 0 0 0; color:white; font-size:15px;">
                Confidence: {ml_pred['confidence']*100:.1f}% | High Quality Probability: {prob_pct:.1f}%
            </p>
            <p style="margin:2px 0 0 0; font-size:12px; opacity:0.9;">
                Engine: {ml_pred.get('model_type', 'Trained Classifier')}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(build_gauge_chart(overall_score), use_container_width=True)

    with c_right:
        st.markdown("#### EEAT Four-Pillar Balance")
        st.plotly_chart(build_radar_chart(subscores), use_container_width=True)

        # Subscore numbers
        sc_cols = st.columns(4)
        sc_cols[0].metric("Experience", f"{subscores['experience']}/100")
        sc_cols[1].metric("Expertise", f"{subscores['expertise']}/100")
        sc_cols[2].metric("Authoritativeness", f"{subscores['authoritativeness']}/100")
        sc_cols[3].metric("Trust", f"{subscores['trust']}/100")

    # Download Buttons
    st.markdown("---")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        json_data = json.dumps(analysis_result, indent=2)
        st.download_button(
            label="Download Full Analysis (JSON)",
            data=json_data,
            file_name="seo_analysis_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with d_col2:
        kw_df = pd.DataFrame(analysis_result["ranked_keywords"])
        csv_data = kw_df.to_csv(index=False)
        st.download_button(
            label="Download Keywords (CSV)",
            data=csv_data,
            file_name="target_keywords.csv",
            mime="text/csv",
            use_container_width=True,
        )

# Tab 2: Keywords & Trends
with tab2:
    st.subheader("Keyword Extraction & Search Demand Engine")

    if analysis_result["trend_source"] == "offline_estimate":
        st.warning("**Note**: Using deterministic offline search-demand estimate (Google Trends rate limited or offline mode active). The system continues to operate fully offline.")

    keywords = analysis_result["ranked_keywords"]
    if not keywords:
        st.info("No keywords extracted.")
    else:
        kw_df = pd.DataFrame(keywords)
        # Rename for clean display
        disp_df = kw_df.copy()
        disp_df = disp_df.rename(columns={
            "keyword": "Target Keyword",
            "final_score": "Composite Score",
            "relevance": "Relevance (NLP)",
            "trend": "Trend Interest (0-100)",
            "method": "Engine Origin",
        })

        col_k1, col_k2 = st.columns([1.1, 0.9])
        with col_k1:
            st.markdown("#### Top Recommended Keywords")
            st.dataframe(
                disp_df[["Target Keyword", "Composite Score", "Relevance (NLP)", "Trend Interest (0-100)", "Engine Origin"]],
                use_container_width=True,
                height=350,
            )

        with col_k2:
            st.markdown("#### Recommendation Scores (0.7*Rel + 0.3*Trend)")
            chart_df = kw_df.sort_values(by="final_score", ascending=True).tail(10)
            fig_bar = px.bar(
                chart_df,
                x="final_score",
                y="keyword",
                orientation="h",
                color="method",
                labels={"final_score": "Composite Score", "keyword": "Keyword"},
                color_discrete_map={"Both": "#2ECC71", "KeyBERT": "#3498DB", "YAKE": "#F39C12"},
            )
            fig_bar.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig_bar, use_container_width=True)

        # Side by side: Relevance vs Trend Demand
        st.markdown("#### Semantic Relevance vs Search Demand Interest")
        fig_scatter = px.scatter(
            kw_df,
            x="relevance",
            y="trend",
            size="final_score",
            color="method",
            text="keyword",
            labels={"relevance": "NLP Semantic Relevance", "trend": "Search Demand Interest (Google Trends)"},
            title="Keyword Strategic Matrix (High Relevance & High Search Demand = Top Quadrant)",
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(height=400)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # SEO Metadata recommendations
    st.markdown("---")
    st.subheader("AI-Generated SEO Title & Meta Description")
    seo_meta = analysis_result.get("seo_metadata_recommendations", {})
    m_c1, m_c2 = st.columns(2)
    with m_c1:
        st.markdown("**Suggested Title Tag (SEO-Optimized):**")
        st.info(f"**{seo_meta.get('suggested_title')}**")
        st.caption(f"Length: {len(seo_meta.get('suggested_title', ''))} characters (Ideal: 50-60)")
    with m_c2:
        st.markdown("**Suggested Meta Description:**")
        st.info(seo_meta.get("suggested_meta_description"))
        st.caption(f"Length: {len(seo_meta.get('suggested_meta_description', ''))} characters (Ideal: 140-160)")

# Tab 3: EEAT Details
with tab3:
    st.subheader("Comprehensive EEAT Feature Matrix")
    st.markdown("All 29 underlying features evaluated against search quality thresholds:")

    feats = analysis_result["eeat_features"]

    # Benchmark definitions
    feature_benchmark_rules = [
        # (Feature, Category, Format, Target Benchmark, Condition lambda -> "Pass"|"Warn"|"Fail")
        ("word_count", "Depth", "{:.0f}", ">= 800 words", lambda v: "Pass" if v >= 800 else ("Warn" if v >= 400 else "Fail")),
        ("flesch_reading_ease", "Readability", "{:.1f}", "45 - 80 (Accessible)", lambda v: "Pass" if 45 <= v <= 80 else ("Warn" if 35 <= v < 45 or 80 < v <= 90 else "Fail")),
        ("avg_sentence_length", "Readability", "{:.1f}", "< 20 words", lambda v: "Pass" if v <= 20 else ("Warn" if v <= 25 else "Fail")),
        ("citation_count", "Authority", "{:.0f}", ">= 2 citations", lambda v: "Pass" if v >= 2 else "Fail"),
        ("has_author", "Trust", "{:.0f}", "Author present (1)", lambda v: "Pass" if v >= 1 else "Fail"),
        ("has_author_bio", "Trust", "{:.0f}", "Bio present (1)", lambda v: "Pass" if v >= 1 else "Warn"),
        ("has_credentials_keyword", "Authority", "{:.0f}", "Credentials present (1)", lambda v: "Pass" if v >= 1 else "Warn"),
        ("first_person_experience_count", "Experience", "{:.0f}", ">= 1 first-person signal", lambda v: "Pass" if v >= 1 else "Warn"),
        ("has_examples", "Experience", "{:.0f}", "Examples present (1)", lambda v: "Pass" if v >= 1 else "Warn"),
        ("named_entity_count", "Expertise", "{:.0f}", ">= 10 entities", lambda v: "Pass" if v >= 10 else ("Warn" if v >= 5 else "Fail")),
        ("number_stat_count", "Expertise", "{:.0f}", ">= 3 statistics", lambda v: "Pass" if v >= 3 else "Warn"),
        ("technical_term_ratio", "Expertise", "{:.3f}", "> 0.08", lambda v: "Pass" if v >= 0.08 else "Warn"),
        ("has_references_section", "Authority", "{:.0f}", "References present (1)", lambda v: "Pass" if v >= 1 else "Warn"),
        ("https_flag", "Trust", "{:.0f}", "HTTPS active (1)", lambda v: "Pass" if v >= 1 else "Fail"),
        ("has_date", "Freshness", "{:.0f}", "Date verified (1)", lambda v: "Pass" if v >= 1 else "Warn"),
        ("days_since_updated", "Freshness", "{:.0f}", "< 365 days", lambda v: "Pass" if v <= 365 else ("Warn" if v <= 730 else "Fail")),
        ("clickbait_phrase_count", "Spam Risk", "{:.0f}", "0 clickbait phrases", lambda v: "Pass" if v == 0 else "Fail"),
        ("keyword_stuffing_score", "Spam Risk", "{:.2f}%", "< 3.5%", lambda v: "Pass" if v <= 3.5 else ("Warn" if v <= 4.5 else "Fail")),
        ("all_caps_ratio", "Spam Risk", "{:.3f}", "< 0.03", lambda v: "Pass" if v <= 0.03 else "Warn"),
        ("exclamation_ratio", "Spam Risk", "{:.3f}", "< 0.20", lambda v: "Pass" if v <= 0.20 else "Warn"),
    ]

    status_icons = {"Pass": "Pass", "Warn": "Attention", "Fail": "Fail"}
    matrix_rows = []
    for f_name, cat, fmt, bench, cond in feature_benchmark_rules:
        val = feats.get(f_name, 0.0)
        status = cond(val)
        matrix_rows.append({
            "Feature": f_name.replace("_", " ").title(),
            "Pillar": cat,
            "Current Value": fmt.format(val),
            "Benchmark": bench,
            "Evaluation": status_icons.get(status, status),
        })

    m_df = pd.DataFrame(matrix_rows)
    st.dataframe(m_df, use_container_width=True, height=450)

# Tab 4: Suggestions
with tab4:
    st.subheader("Prioritized Content Recommendations")
    st.markdown("Actionable checklist ranked by search visibility and trust impact:")

    suggestions = analysis_result.get("suggestions", [])
    if not suggestions:
        st.success("Excellent! Your content satisfies all key EEAT standards with no urgent deficiencies.")
    else:
        for idx, s in enumerate(suggestions, 1):
            prio = s.get("priority", "Medium")
            cat = s.get("category", "General")
            issue = s.get("issue", "")
            rec = s.get("suggestion", "")

            badge_style = "badge-high" if prio == "High" else ("badge-med" if prio == "Medium" else "badge-low")

            st.markdown(f"""
            <div style="background:#ffffff; border:1px solid #e0e0e0; border-radius:8px; padding:12px 16px; margin-bottom:10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-weight:700; color:#333;">{idx}. {issue}</span>
                    <div>
                        <span class="{badge_style}">{prio.upper()} PRIORITY</span>
                        <span style="background:#f0f0f0; color:#555; padding:4px 8px; border-radius:4px; font-size:12px; margin-left:6px;">{cat}</span>
                    </div>
                </div>
                <div style="margin-top:8px; color:#444; font-size:14px; line-height:1.4;">
                    <strong>Recommendation:</strong> {rec}
                </div>
            </div>
            """, unsafe_allow_html=True)

# Tab 5: Model Performance
with tab5:
    st.subheader("Machine Learning Evaluation & Artifacts")

    comp_csv = RESULTS_DIR / "model_comparison.csv"
    if comp_csv.exists():
        st.markdown("#### Classifier Comparison on Stratified 5-Fold Cross-Validation")
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, use_container_width=True)

    cm_img = RESULTS_DIR / "confusion_matrix.png"
    roc_img = RESULTS_DIR / "roc_curve.png"
    fi_img = RESULTS_DIR / "feature_importance.png"
    kw_bench_img = RESULTS_DIR / "keyword_benchmark.png"
    kw_bench_csv = RESULTS_DIR / "keyword_benchmark.csv"

    st.markdown("---")
    st.markdown("#### Diagnostic ROC & Confusion Matrix")
    p_c1, p_c2 = st.columns(2)
    with p_c1:
        if cm_img.exists():
            st.image(str(cm_img), caption="Confusion Matrix (Tuned Classifier)", use_container_width=True)
    with p_c2:
        if roc_img.exists():
            st.image(str(roc_img), caption="Receiver Operating Characteristic (ROC) Comparison", use_container_width=True)

    st.markdown("---")
    st.markdown("#### Top 15 Feature Importances")
    if fi_img.exists():
        st.image(str(fi_img), caption="EEAT Gini Feature Importance", use_container_width=True)

    st.markdown("---")
    st.markdown("#### Keyword Extraction Benchmark on Inspec Dataset")
    if kw_bench_csv.exists():
        st.dataframe(pd.read_csv(kw_bench_csv), use_container_width=True)
    if kw_bench_img.exists():
        st.image(str(kw_bench_img), caption="Keyword Benchmark Comparison", use_container_width=True)

# Tab 6: About & Architecture
with tab6:
    st.subheader("System Architecture & Engineering Methodology")

    st.markdown("""
    ### Project Overview
    **Practical SEO Assistant** is an end-to-end artificial intelligence and natural language processing tool designed to evaluate and optimize web content according to Google's Search Quality Evaluator Guidelines (EEAT) and real search demand.

    ```
    [Input: Raw Text or Webpage URL]
                   │
                   ▼
       [Fetcher & Preprocessor]
        ├── Trafilatura & BeautifulSoup HTML Parser
        └── Regex & Unicode Text Normalization
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
    [Keyword Engine]     [EEAT Engine]
     ├── KeyBERT (MiniLM) ├── 29 Linguistic & Trust Features
     ├── YAKE (Statistical)├── 4 EEAT Pillar Subscores
     ├── Normalized Fusion├── ML Classification (High/Low)
     └── Google Trends    └── Rule-Based Suggestions
         (pytrends + cache)
         └─────────┬─────────┘
                   │
                   ▼
      [Unified Pipeline Output]
      Interactive Streamlit Dashboard
    ```

    ### Key Technical Innovations
    1. **Dual-Model Keyword Fusion**: Harmonizes semantic embeddings (KeyBERT with MMR diversity) with unsupervised lexical statistics (YAKE). Keywords identified by both paradigms receive a 15% intersection boost.
    2. **Real Search Demand Modulation**: Integrates Google Trends interest scores ($0.7 \times \text{Relevance} + 0.3 \times \text{Trend}$) with full offline fallback resilience.
    3. **Google EEAT Quantified**: Extracts 29 granular metrics spanning readability, clinical/academic citations, author credentials, first-person observational tests, and spam risk factors.
    4. **Trained ML Classifier Pipeline**: Evaluates Logistic Regression, Random Forest, Gradient Boosting, and SVM with 5-fold cross-validation and hyperparameter optimization.
    """)
