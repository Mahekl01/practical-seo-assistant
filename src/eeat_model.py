"""Machine Learning models for EEAT Content Quality Classification."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.eeat_features import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "eeat_model.joblib"

_CACHED_MODEL_BUNDLE = None


def load_model(model_path: Optional[Path] = None):
    """Load trained EEAT classification bundle from disk."""
    global _CACHED_MODEL_BUNDLE
    if _CACHED_MODEL_BUNDLE is not None and model_path is None:
        return _CACHED_MODEL_BUNDLE

    p = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not p.exists():
        logger.warning(f"Model file not found at {p}. Will use heuristic fallback.")
        return None

    try:
        bundle = joblib.load(p)
        if model_path is None:
            _CACHED_MODEL_BUNDLE = bundle
        return bundle
    except Exception as e:
        logger.error(f"Failed to load model from {p}: {e}")
        return None


def predict_eeat(
    features: Dict[str, float],
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Predict content quality (High vs Low) given extracted EEAT features.
    
    Args:
        features: Feature dictionary matching FEATURE_COLUMNS.
        model_path: Optional path to .joblib model.
        
    Returns:
        Dict with prediction, label, probability, confidence, and top_contributing_features.
    """
    bundle = load_model(model_path)

    # Heuristic fallback if model not yet trained
    if bundle is None:
        # Transparent rule-based fallback
        word_count = features.get("word_count", 0)
        citations = features.get("citation_count", 0)
        author = features.get("has_author", 0)
        clickbait = features.get("clickbait_phrase_count", 0)
        flesch = features.get("flesch_reading_ease", 50)

        score = (
            (1.0 if word_count >= 600 else 0.0) * 0.25
            + (1.0 if citations >= 2 else 0.0) * 0.25
            + (1.0 if author > 0 else 0.0) * 0.25
            + (1.0 if 40 <= flesch <= 80 else 0.0) * 0.15
            + (0.0 if clickbait > 0 else 0.10)
        )
        pred = 1 if score >= 0.55 else 0
        prob = min(0.98, max(0.02, score))
        return {
            "prediction": pred,
            "label": "High Quality" if pred == 1 else "Low Quality",
            "probability": round(prob, 4),
            "confidence": round(prob if pred == 1 else 1.0 - prob, 4),
            "top_features": [
                ("word_count", features.get("word_count", 0)),
                ("citation_count", features.get("citation_count", 0)),
                ("has_author", features.get("has_author", 0)),
                ("flesch_reading_ease", features.get("flesch_reading_ease", 0)),
            ],
            "model_type": "Rule-based Fallback",
        }

    model = bundle.get("model")
    feature_cols = bundle.get("feature_names", FEATURE_COLUMNS)

    # Build input DataFrame matching trained feature names
    row = pd.DataFrame([[float(features.get(c, 0.0)) for c in feature_cols]], columns=feature_cols)

    pred = int(model.predict(row)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row)[0]
        prob_high = float(probs[1])
    else:
        # Decision function fallback
        df_val = float(model.decision_function(row)[0])
        prob_high = 1.0 / (1.0 + np.exp(-df_val))

    confidence = prob_high if pred == 1 else (1.0 - prob_high)

    # Extract top contributing features
    top_features = []
    clf = model.named_steps.get("classifier") if hasattr(model, "named_steps") else model
    if hasattr(clf, "feature_importances_"):
        imps = clf.feature_importances_
        sorted_idx = np.argsort(imps)[::-1][:5]
        top_features = [(feature_cols[i], round(float(features.get(feature_cols[i], 0.0)), 2)) for i in sorted_idx]
    elif hasattr(clf, "coef_"):
        coefs = np.abs(clf.coef_[0])
        sorted_idx = np.argsort(coefs)[::-1][:5]
        top_features = [(feature_cols[i], round(float(features.get(feature_cols[i], 0.0)), 2)) for i in sorted_idx]

    return {
        "prediction": pred,
        "label": "High Quality" if pred == 1 else "Low Quality",
        "probability": round(prob_high, 4),
        "confidence": round(confidence, 4),
        "top_features": top_features,
        "model_type": bundle.get("model_name", "Trained ML Model"),
    }


def train_and_compare_models(
    df: pd.DataFrame,
    results_dir: Path,
    models_dir: Path,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train Logistic Regression, Random Forest, Gradient Boosting, SVM.
    
    Evaluates 5-fold CV and 80/20 stratified test split. Hyperparameter tunes best model.
    Saves metrics CSV, confusion matrix, ROC curve, feature importance PNGs, and best model joblib.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].astype(int).copy()

    # Fill any accidental missing values
    X = X.fillna(0.0)

    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=random_state, max_iter=1000)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=random_state)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GradientBoostingClassifier(n_estimators=100, random_state=random_state)),
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(probability=True, random_state=random_state)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    comparison_records = []
    fitted_models = {}
    test_predictions = {}

    for name, pipe in models.items():
        logger.info(f"Training and validating {name}...")
        # 5-fold cross-validation F1
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")

        # Fit on 80% train set
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        # Test set evaluation
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        test_predictions[name] = (y_pred, y_prob)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)

        comparison_records.append({
            "Model": name,
            "CV_Accuracy_Mean": round(float(cv_acc.mean()), 4),
            "CV_Accuracy_Std": round(float(cv_acc.std()), 4),
            "CV_F1_Mean": round(float(cv_f1.mean()), 4),
            "Test_Accuracy": round(float(acc), 4),
            "Test_Precision": round(float(prec), 4),
            "Test_Recall": round(float(rec), 4),
            "Test_F1": round(float(f1), 4),
            "Test_ROC_AUC": round(float(roc_auc), 4),
        })

    comp_df = pd.DataFrame(comparison_records).sort_values(by="Test_F1", ascending=False)
    comp_csv_path = results_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv_path, index=False)
    logger.info(f"Saved model comparison table to {comp_csv_path}")

    # Identify best candidate based on Test F1
    best_candidate_name = comp_df.iloc[0]["Model"]
    logger.info(f"Top candidate: {best_candidate_name}. Running GridSearchCV hyperparameter tuning...")

    # Hyperparameter tuning
    if "Random Forest" in best_candidate_name:
        param_grid = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 10, 20],
            "classifier__min_samples_split": [2, 5],
        }
    elif "Gradient Boosting" in best_candidate_name:
        param_grid = {
            "classifier__n_estimators": [100, 150],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [3, 5],
        }
    elif "Support Vector" in best_candidate_name:
        param_grid = {
            "classifier__C": [0.5, 1.0, 2.0],
            "classifier__gamma": ["scale", "auto"],
        }
    else:
        param_grid = {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__solver": ["lbfgs", "liblinear"],
        }

    grid_search = GridSearchCV(
        models[best_candidate_name],
        param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    # Final evaluation of tuned best model
    y_pred_best = best_model.predict(X_test)
    y_prob_best = best_model.predict_proba(X_test)[:, 1]

    final_metrics = {
        "best_model_name": best_candidate_name,
        "best_params": grid_search.best_params_,
        "accuracy": round(float(accuracy_score(y_test, y_pred_best)), 4),
        "precision": round(float(precision_score(y_test, y_pred_best, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred_best, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred_best, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob_best)), 4),
    }

    # 1. Save Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low Quality (0)", "High Quality (1)"],
        yticklabels=["Low Quality (0)", "High Quality (1)"],
    )
    plt.title(f"Confusion Matrix - {best_candidate_name} (Tuned)\nF1 Score: {final_metrics['f1']:.4f}")
    plt.ylabel("Ground Truth")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = results_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # 2. Save ROC Curve Plot
    plt.figure(figsize=(7, 6))
    for name in fitted_models.keys():
        _, prob = test_predictions[name]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    # Also plot tuned best model
    fpr_b, tpr_b, _ = roc_curve(y_test, y_prob_best)
    plt.plot(fpr_b, tpr_b, "k--", linewidth=2, label=f"Tuned {best_candidate_name} (AUC = {final_metrics['roc_auc']:.3f})")

    plt.plot([0, 1], [0, 1], "r:", alpha=0.6, label="Random Chance (0.50)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Content Quality Classifiers")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = results_dir / "roc_curve.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()

    # 3. Save Top 15 Feature Importances Plot
    clf = best_model.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        # Fallback to Random Forest importances
        rf_clf = fitted_models["Random Forest"].named_steps["classifier"]
        importances = rf_clf.feature_importances_

    feat_df = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": importances,
    }).sort_values(by="Importance", ascending=False).head(15)

    plt.figure(figsize=(9, 6))
    sns.barplot(data=feat_df, x="Importance", y="Feature", palette="viridis")
    plt.title(f"Top 15 Feature Importances - {best_candidate_name}")
    plt.xlabel("Relative Importance Score")
    plt.ylabel("EEAT Feature")
    plt.tight_layout()
    fi_path = results_dir / "feature_importance.png"
    plt.savefig(fi_path, dpi=300)
    plt.close()

    # 4. Save trained model bundle
    bundle = {
        "model": best_model,
        "model_name": f"{best_candidate_name} (Tuned)",
        "feature_names": FEATURE_COLUMNS,
        "metrics": final_metrics,
        "all_model_metrics": comp_df.to_dict(orient="records"),
    }
    model_save_path = models_dir / "eeat_model.joblib"
    joblib.dump(bundle, model_save_path)
    logger.info(f"Saved trained best model to {model_save_path}")

    return {
        "comparison_table": comp_df,
        "final_metrics": final_metrics,
        "model_path": str(model_save_path),
        "plots": [str(cm_path), str(roc_path), str(fi_path)],
    }
