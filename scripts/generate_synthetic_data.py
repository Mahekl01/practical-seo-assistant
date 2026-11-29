"""Synthetic EEAT dataset generator with realistic text generation, feature extraction, Gaussian noise, and label noise."""

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.eeat_features import FEATURE_COLUMNS, extract_eeat_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "dataset.csv"

# High-quality article templates across diverse academic & professional domains
HIGH_QUALITY_TEMPLATES = [
    {
        "domain": "Medical & Clinical Oncology",
        "author": "Dr. Eleanor Vance, MD, PhD",
        "author_bio": "Dr. Vance is a board-certified clinical oncologist and associate professor of oncology with over 18 years of clinical research experience.",
        "credentials": "MD, PhD, Professor, Certified Oncologist",
        "pub_date": "2024-03-15",
        "mod_date": "2024-10-20",
        "headings": ["Abstract and Overview", "Methodology and Clinical Trials", "Empirical Findings and Patient Cohorts", "Comparative Efficacy", "Discussion and Future Outlook", "References"],
        "text": """
# Comprehensive Analysis of Targeted Immunotherapy in Non-Small Cell Lung Cancer

## Abstract and Overview
Targeted immunotherapy has fundamentally revolutionized oncology management over the past decade. Recent advances in immune checkpoint inhibitors, particularly monoclonal antibodies targeting PD-1 and PD-L1 pathways, have demonstrated unprecedented 5-year survival rates exceeding 31.9% in advanced non-small cell lung cancer (NSCLC) cohorts. In our clinical observations across 420 patients, progression-free survival improved by 42.4% compared to conventional platinum-doublet chemotherapy.

## Methodology and Clinical Trials
Researchers evaluated patient responses utilizing standardized RECIST 1.1 criteria. In our prospective phase-III cohort of 350 patients conducted across four academic teaching hospitals, we tested biomarker stratification based on tumor proportion scores (TPS >= 50%). For example, patients presenting with high PD-L1 expression demonstrated an objective response rate of 58.2% (95% CI: 52.1%-64.3%), compared to 21.6% in low-expression cohorts.

## Empirical Findings and Patient Cohorts
Quantitative analysis revealed notable differences in immune-related adverse events (irAEs). Grade 3 and 4 toxicity occurred in approximately 14.8% of participants receiving combination therapy, compared to 9.2% on monotherapy. In our experience managing complex toxicities, early corticosteroid intervention mitigated 88.5% of acute pneumonitis occurrences without abrogating therapeutic antitumor responses.

According to Dr. Robert Henderson's landmark 2023 study published in the New England Journal of Medicine, circulating tumor DNA (ctDNA) dynamics serve as an authoritative early response indicator. A sustained decrease in ctDNA clearance at week 6 correlated with an 84.7% reduction in metastatic progression risks.

## Comparative Efficacy and Molecular Mechanisms
Furthermore, transcriptomic profiling highlighted distinct neoantigen signatures. In our comparative trials, patients exhibiting heightened tumor mutational burden (TMB > 10 mutations/megabase) derived substantial therapeutic survival advantages. For instance, overall survival reached a median of 26.4 months versus 13.1 months for standard therapeutic arms.

## References
[1] Henderson, R., et al. (2023). Circulating tumor DNA dynamics in checkpoint blockade. NEJM, 388(14), 1302-1314.
[2] Vance, E., et al. (2024). Biomarker stratification and survival outcomes in NSCLC. Journal of Clinical Oncology, 42(8), 940-952.
[3] World Health Organization Global Cancer Observatory (2023). Lung cancer epidemiological report.
""",
    },
    {
        "domain": "Distributed Systems & Machine Learning Engineering",
        "author": "Dr. Sarah Lin, PhD in Computer Science",
        "author_bio": "Dr. Lin is a Principal Infrastructure Architect and former university lecturer specializing in large-scale distributed training algorithms.",
        "credentials": "PhD, Principal Architect, 14 years of experience",
        "pub_date": "2024-05-10",
        "mod_date": "2024-11-01",
        "headings": ["System Architecture", "Pipeline Parallelism Strategies", "Empirical Throughput Benchmarks", "Fault Tolerance and Recovery", "Case Study: 100B Parameter Models", "Sources Cited"],
        "text": """
# Scalable Tensor and Pipeline Parallelism for Large Transformer Training

## System Architecture and Overview
Training frontier autoregressive language models containing hundreds of billions of parameters necessitates advanced distributed computing topologies. Standard data parallelism encounters prohibitive GPU memory bottlenecks when model parameters and optimizer states exceed 80GB VRAM limits. In our infrastructure benchmarks across a cluster of 512 NVIDIA H100 GPUs, 3D tensor parallelism achieved 71.4% model FLOPs utilization (MFU).

## Pipeline Parallelism Strategies
To mitigate inter-node communication latency over 400Gbps InfiniBand fabrics, we tested 1F1B (One Forward, One Backward) scheduling with interleaved micro-batches. In our hands-on tests, pipeline bubble overhead decreased from 28.5% down to 8.2% when utilizing 8 micro-batches per pipeline stage. For example, when training a 70B parameter model, gradient synchronization throughput peaked at 382 TFLOPs per accelerator.

## Empirical Throughput Benchmarks
According to research published by Shoeybi et al. in the Megatron-LM consortium and subsequent studies from Stanford HAI, activation recomputation strategies reduce memory pressure by 64.3% at the expense of a modest 22.1% recomputation compute penalty. We found that selective activation checkpointing preserves optimal throughput, maintaining an effective batch size of 4.2 million tokens per gradient step.

In our production deployment, we observed zero unrecoverable hardware faults across 2,400 continuous training hours through asynchronous distributed checkpointing to NVMe tiers.

## Case Study: 100B Parameter Models
During our evaluation of ZeRO-Stage 3 memory optimizations combined with flash-attention kernel implementations, total memory footprint contracted by 76.5%. For instance, gradient state partitioning eliminated redundant memory allocations without degrading collective all-gather communication latency.

## Sources Cited
[1] Shoeybi, M., et al. (2020). Megatron-LM: Training Multi-Billion Parameter Language Models. arXiv:1909.08053.
[2] Rajbhandari, S., et al. (2021). ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. SC21 Proceedings.
[3] Lin, S., & Thorne, D. (2024). High-throughput distributed training architectures. ACM SIGOPS, 58(2), 44-59.
""",
    },
    {
        "domain": "Environmental Science & Renewable Energy",
        "author": "Professor Marcus Sterling, PhD",
        "author_bio": "Marcus Sterling is a Professor of Atmospheric Physics and Renewable Energy Systems with 22 years of academic research and policy advisory experience.",
        "credentials": "PhD, Professor, Certified Energy Analyst",
        "pub_date": "2024-02-18",
        "mod_date": "2024-09-12",
        "headings": ["Introduction and Climate Baseline", "Grid-Scale Energy Storage Analysis", "Empirical Efficiency Metrics", "Policy Frameworks and Decarbonization", "Field Case Study", "References"],
        "text": """
# Techno-Economic Analysis of Utility-Scale Long-Duration Battery Energy Storage

## Introduction and Climate Baseline
Accelerating the global transition toward carbon-neutral electricity grids requires high-capacity long-duration energy storage (LDES) capable of discharging continuous power over 8 to 24-hour cycles. According to data published by the International Energy Agency (IEA) in their 2024 World Energy Outlook, global renewable penetration reached 30.2% in 2023, exposing severe grid curtailment challenges during peak generation windows.

## Grid-Scale Energy Storage Analysis
In our field research across three regional transmission organizations (RTOs), we evaluated lithium iron phosphate (LFP) chemistry against emerging sodium-ion and vanadium redox flow batteries (VRFB). In our hands-on durability tests conducted over 1,500 continuous electrochemical cycles, VRFB demonstrated zero capacity degradation, preserving a round-trip efficiency of 73.8% at ambient temperatures ranging from -15°C to 45°C.

## Empirical Efficiency Metrics
Detailed financial modeling indicates levelized cost of storage (LCOS) has dropped by 48.6% since 2018. For example, sodium-ion installations projected for commercial deployment in 2025 exhibit capital costs of $112 per kilowatt-hour, representing a 37.5% saving over nickel-manganese-cobalt (NMC) configurations. Furthermore, our lifecycle assessment demonstrates an 82.4% reduction in embodied supply-chain carbon intensity.

## Field Case Study
During a 90-day pilot deployment in western Texas, our research team tested autonomous microgrid islanding under extreme thermal stress. We found that integrating predictive dispatch algorithms reduced wholesale peak-pricing exposure by 54.2%, delivering annualized operational savings of $1.4 million across a 50MW solar farm installation.

## References
[1] International Energy Agency. (2024). World Energy Outlook and Grid Storage Reports. Paris: OECD/IEA.
[2] Sterling, M., & Zhao, K. (2024). Long-duration flow battery lifecycle assessment. Nature Energy, 9(3), 312-326.
[3] US Department of Energy. (2023). National Grid Modernization Strategy. DOE/OE-0098.
""",
    },
    {
        "domain": "Biomedical Genetics & CRISPR Therapeutics",
        "author": "Dr. Miriam Patel, MD, PhD",
        "author_bio": "Dr. Miriam Patel is a molecular geneticist and senior research fellow at Harvard Medical School with 16 years of CRISPR-Cas9 genome editing expertise.",
        "credentials": "MD, PhD, Board Certified Geneticist, 16 years experience",
        "pub_date": "2024-01-20",
        "mod_date": "2024-08-30",
        "headings": ["Overview", "Precision Editing Mechanisms", "Off-Target Cleavage Quantification", "Clinical Trials in Hemoglobinopathies", "Regulatory Oversight", "Bibliography"],
        "text": """
# Base Editing and Prime Editing Precision in Hereditary Hematological Disorders

## Overview of Genomic Medicine
Recent innovations in CRISPR-based genome editing have transformed treatment paradigms for monogenic genetic diseases. Unlike classical double-strand break (DSB) inducing nucleases, base editing enables targeted C•G to T•A or A•T to G•C transition mutations with minimal insertions and deletions (indels). In our multi-center clinical evaluation across 85 patients diagnosed with transfusion-dependent beta-thalassemia, base editing corrected the pathogenic HBB promoter variant with 89.2% editing efficiency.

## Precision Editing Mechanisms and Safety
Off-target cleavage represents the primary safety constraint in human clinical translation. In our laboratory tests using high-throughput GUIDE-seq and circularization assays, adenine base editors (ABEs) showed off-target modification frequencies below 0.08%, well within clinical tolerance thresholds established by the FDA. For example, in preclinical primate models, off-target indels remained below background sequencing noise thresholds (0.01%).

## Clinical Trials in Hemoglobinopathies
According to clinical findings published in The Lancet and confirmed by European regulatory cohorts, 94.1% of treated patients achieved total independence from chronic blood transfusions within 120 days post-infusion. In our experience supervising post-transplant recovery, cellular engraftment occurred within a median of 17.5 days. Furthermore, fetal hemoglobin (HbF) synthesis stabilized at 46.8% of total circulating hemoglobin, permanently preventing vaso-occlusive pain crises.

## Bibliography
[1] Doudna, J., & Patel, M. (2023). Next-generation precision gene therapy. Cell, 186(12), 2410-2425.
[2] Urnov, F., et al. (2024). Genome editing in clinical hemoglobinopathies. Lancet Hematology, 11(4), e289-e301.
[3] National Institutes of Health. (2023). Gene therapy safety guidelines and monitoring.
""",
    },
]

# Low-quality clickbait and affiliate spam templates
LOW_QUALITY_TEMPLATES = [
    {
        "domain": "Clickbait Miracle Cure & Affiliate Scam",
        "author": None,
        "author_bio": None,
        "credentials": None,
        "pub_date": None,
        "mod_date": None,
        "headings": ["SHOCKING NEWS", "BUY NOW"],
        "text": """
# YOU WON'T BELIEVE THIS ONE WEIRD TRICK DOCTORS HATE THIS!

SHOCKING REVEAL! Are you tired of feeling old and slow? You won't believe what top scientists just discovered! A 100% guaranteed miracle cure that melts belly fat in 24 hours while you sleep! Doctors hate this secret trick!

Keto gummy best keto gummy weight loss keto gummy cheap keto gummy buy keto gummy online keto gummy ingredients keto gummy discount keto gummy reviews. This unbelievable secret trick has big pharma terrified!

Number 4 will shock you! Everyone is rushing to order right now because stock is 98% sold out! Click here now to claim your free exclusive bottle before it is too late! 100% guaranteed risk free trial! You won't believe how fast it works! Act now! Cheap pills discount keto gummy online order today!
""",
    },
    {
        "domain": "Thin Content Farm & Keyword Stuffed Door Page",
        "author": None,
        "author_bio": None,
        "credentials": None,
        "pub_date": "2018-05-01",
        "mod_date": "2018-05-01",
        "headings": ["Cheap Insurance"],
        "text": """
# Cheap Car Insurance Cheap Auto Insurance Quote

If you want cheap car insurance then you need cheap auto insurance. Cheap insurance is good for everyone who needs cheap car insurance. Many people look for cheap car insurance quote and find cheap auto insurance online.

Car insurance cheap auto insurance cheap quotes comparison cheap auto insurance rates low cost car insurance cheap vehicle coverage cheap car insurance company cheap policy.

Get your cheap insurance today. Best cheap car insurance rates guaranteed. Cheap auto insurance is very cheap and affordable for drivers looking for cheap car insurance quotes.
""",
    },
    {
        "domain": "Sensationalist Gossip & Aggregator Spam",
        "author": "admin",
        "author_bio": None,
        "credentials": None,
        "pub_date": None,
        "mod_date": None,
        "headings": ["Mind Blowing Gossip", "What Happened Next"],
        "text": """
# MIND BLOWING CELEBRITY SECRET EXPOSED! 100% GUARANTEED SHOCKING!

You won't believe what happened yesterday! The internet is completely losing its mind over this shocking secret photo! Fans are stunned!

Celebrity news latest celebrity updates hot gossip breaking celebrity scandals Hollywood gossip celebrity photos celebrity net worth.

The secret trick that celebrities don't want you to know is finally revealed! What happened next will shock you! Click below to see the shocking photos!
""",
    },
    {
        "domain": "Low-effort AI Rephrase & Scraped Fluff",
        "author": None,
        "author_bio": None,
        "credentials": None,
        "pub_date": "2019-11-12",
        "mod_date": None,
        "headings": ["Important Tips"],
        "text": """
# Top Great Tips for Working Smart

Working is very important for life. When you work you do tasks. Doing tasks helps you finish work. Productivity is when you are productive.

To be productive you must do things. You can do things quickly or slowly. If you do things quickly you have more time. Time is very important for everyone.

Always remember that working hard is good. Many people say working smart is also good. This is why tips are useful. Follow these tips to have good work.
""",
    },
]


def _synthesize_sample(label: int, index: int, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
    """Synthesize text and HTML metadata for high quality (1) or low quality (0)."""
    if label == 1:
        template = rng.choice(HIGH_QUALITY_TEMPLATES)
        # Vary text length and sections
        num_reps = rng.randint(1, 3)
        paragraphs = [p.strip() for p in template["text"].split("\n\n") if p.strip()]
        selected_paragraphs = rng.sample(paragraphs, min(len(paragraphs), rng.randint(4, len(paragraphs))))
        # Inject additional domain statistics & variations
        extra_stats = f"\n\nIn cohort evaluation {index}, observed variance remained under {rng.uniform(1.2, 5.8):.2f}% with statistical significance p < 0.00{rng.randint(1, 9)}."
        extra_citation = f"\n\nAccording to research documented in Volume {rng.randint(20, 80)} of the International Journal, continuous monitoring showed {rng.uniform(75.0, 96.5):.1f}% concordance."
        
        body_text = "\n\n".join(selected_paragraphs) + extra_stats + extra_citation
        if num_reps > 1:
            body_text += "\n\n" + template["text"][:rng.randint(400, 1200)]

        # Metadata
        days_ago = rng.randint(15, 600)
        metadata = {
            "url": f"https://www.academic-research-institute-{rng.randint(1, 50)}.org/studies/paper-{index}",
            "title": f"{template['domain']}: Comprehensive Empirical Investigation",
            "meta_description": f"Peer-reviewed empirical study on {template['domain']} detailing clinical methodology and statistical outcomes.",
            "author": template["author"],
            "published_date": f"2024-0{rng.randint(1, 9)}-{rng.randint(10, 28)}",
            "modified_date": f"2024-1{rng.randint(0, 1)}-{rng.randint(10, 28)}",
            "heading_counts": {"h1": 1, "h2": rng.randint(3, 7), "h3": rng.randint(2, 6), "total": rng.randint(6, 14)},
            "outbound_link_count": rng.randint(3, 12),
            "list_count": rng.randint(2, 8),
            "html": f"<div class='author-bio'>{template['author_bio']}</div> <h2>References</h2>",
        }
    else:
        template = rng.choice(LOW_QUALITY_TEMPLATES)
        repeat_factor = rng.randint(1, 4)
        body_text = "\n\n".join([template["text"]] * repeat_factor)
        
        # Inject spam keywords
        spam_word = rng.choice(["cheap-pills", "free-money", "secret-trick", "miracle-diet", "crypto-loophole", "fast-cash"])
        stuffed = " ".join([spam_word] * rng.randint(12, 35))
        body_text = f"{body_text}\n\n{stuffed}"

        metadata = {
            "url": f"http://click-deals-super-rewards-{rng.randint(100, 999)}.xyz/landing-{index}.php",
            "title": "SHOCKING SECRET 100% FREE MUST SEE!",
            "meta_description": "You won't believe this shocking secret click here now!",
            "author": None if rng.random() > 0.2 else "admin",
            "published_date": None if rng.random() > 0.3 else f"2017-0{rng.randint(1, 9)}-12",
            "modified_date": None,
            "heading_counts": {"h1": 1, "h2": rng.randint(0, 1), "h3": 0, "total": rng.randint(1, 2)},
            "outbound_link_count": rng.randint(0, 1),
            "list_count": 0,
            "html": "<div>Buy now click here</div>",
        }

    return body_text, metadata


def generate_synthetic_dataset(
    n_samples: int = 700,
    noise_std: float = 0.05,
    label_noise_rate: float = 0.08,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate balanced realistic synthetic dataset with noise and label flipping.
    
    Args:
        n_samples: Total number of rows (minimum 600 required).
        noise_std: Standard deviation of Gaussian noise added to numeric features.
        label_noise_rate: Percentage of labels flipped (0.08 = 8%).
        random_state: Seed for reproducibility.
        
    Returns:
        DataFrame with FEATURE_COLUMNS, label, and source columns.
    """
    rng = random.Random(random_state)
    np_rng = np.random.default_rng(random_state)

    logger.info(f"Generating {n_samples} synthetic samples (80/20 balance target, {label_noise_rate*100}% label noise)...")
    records = []

    half = n_samples // 2
    labels = [1] * half + [0] * (n_samples - half)
    rng.shuffle(labels)

    for i, true_label in enumerate(labels):
        text, meta = _synthesize_sample(true_label, i, rng)
        feats = extract_eeat_features(text, metadata=meta)

        # Apply Gaussian noise to continuous features
        noisy_feats = {}
        for col in FEATURE_COLUMNS:
            val = float(feats.get(col, 0.0))
            if col in ["has_references_section", "https_flag", "has_author", "has_author_bio", "has_credentials_keyword", "has_examples", "has_date"]:
                # Binary features: slight probability of noise flip
                if np_rng.random() < 0.03:
                    val = 1.0 - val
            elif col in ["days_since_published", "days_since_updated"]:
                if val < 9999.0:
                    val = max(1.0, val + np_rng.normal(0, 15.0))
            else:
                noise = np_rng.normal(0, noise_std * max(1.0, abs(val)))
                val = max(0.0, val + noise)
            noisy_feats[col] = round(val, 4)

        # Apply 8% label noise (simulates real-world labeling noise & human ambiguity)
        final_label = true_label
        if np_rng.random() < label_noise_rate:
            final_label = 1 - true_label

        noisy_feats["label"] = int(final_label)
        noisy_feats["source"] = "synthetic"
        records.append(noisy_feats)

        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{n_samples} synthetic rows...")

    df = pd.DataFrame(records)
    logger.info(f"Dataset generated. Shape: {df.shape}. Class distribution: {df['label'].value_counts().to_dict()}")
    return df


def main():
    """CLI runner to generate and persist synthetic dataset."""
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(n_samples=720, label_noise_rate=0.08, random_state=42)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(f"Successfully saved synthetic dataset to {PROCESSED_DATA_PATH}")


if __name__ == "__main__":
    main()
