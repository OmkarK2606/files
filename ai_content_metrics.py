# src/evaluation/ai_content_metrics.py
"""
Research-grade evaluation metrics for AI content detection.

Changes from original:
  - Was 12 lines, never called from notebooks
  - Now: full evaluation suite called from notebook PART 6
  - Added: AUROC, ECE, calibration curve, PR curve,
           threshold analysis table, per-source breakdown,
           confidence distribution plots
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib         import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.calibration import calibration_curve


def evaluate(
    y_true:     np.ndarray,
    y_pred:     np.ndarray,
    probs:      np.ndarray,
    label_names: list = None,
    save_dir:   str   = None,
    verbose:    bool  = True,
) -> dict:
    """
    Full research-grade evaluation.

    Args:
        y_true:      True binary labels (0=Human, 1=AI)
        y_pred:      Predicted labels
        probs:       Softmax probabilities shape (N, 2)
        label_names: Class names (default: ["Human","AI-Generated"])
        save_dir:    If set, saves all plots to this directory
        verbose:     Print results to stdout

    Returns:
        metrics dict with all computed values
    """
    if label_names is None:
        label_names = ["Human", "AI-Generated"]

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    ai_probs = probs[:, 1]
    metrics  = {}

    # ── Core metrics ───────────────────────────────────────
    metrics["accuracy"]          = float(accuracy_score(y_true, y_pred))
    metrics["auroc"]             = float(roc_auc_score(y_true, ai_probs))
    metrics["average_precision"] = float(
        average_precision_score(y_true, ai_probs)
    )

    if verbose:
        print("=" * 60)
        print("CLASSIFICATION REPORT")
        print("=" * 60)
        print(classification_report(
            y_true, y_pred,
            target_names=label_names,
            digits=4,
        ))
        print(f"Accuracy      : {metrics['accuracy']:.4f}")
        print(f"AUROC         : {metrics['auroc']:.4f}")
        print(f"Avg Precision : {metrics['average_precision']:.4f}")

    # ── Confusion matrix ───────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
    )
    plt.title(
        f"Confusion Matrix  (acc={metrics['accuracy']:.3f})"
    )
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / "ai_confusion_matrix.png", dpi=150)
    plt.show()

    # ── ROC curve ──────────────────────────────────────────
    fpr, tpr, roc_thresh = roc_curve(y_true, ai_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, "b-", lw=2,
             label=f"AUROC = {metrics['auroc']:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — AI Detection")
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / "ai_roc_curve.png", dpi=150)
    plt.show()

    # ── Precision-Recall curve ─────────────────────────────
    prec_arr, rec_arr, pr_thresh = precision_recall_curve(
        y_true, ai_probs
    )
    plt.figure(figsize=(6, 5))
    plt.plot(
        rec_arr, prec_arr, "g-", lw=2,
        label=f"AP = {metrics['average_precision']:.4f}",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / "ai_pr_curve.png", dpi=150)
    plt.show()

    # ── Calibration curve (ECE) ────────────────────────────
    prob_true, prob_pred = calibration_curve(
        y_true, ai_probs, n_bins=10
    )
    ece = float(np.mean(np.abs(prob_true - prob_pred)))
    metrics["ece"] = ece

    plt.figure(figsize=(6, 5))
    plt.plot(
        prob_pred, prob_true, "s-b",
        label=f"Model  ECE={ece:.3f}",
    )
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curve")
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / "ai_calibration_curve.png", dpi=150)
    plt.show()

    if verbose:
        print(f"\nECE (Expected Calibration Error): {ece:.4f}")

    # ── Threshold analysis table ───────────────────────────
    if verbose:
        print("\nThreshold Analysis:")
        print(
            f"{'Threshold':>10} {'Accuracy':>10} "
            f"{'Precision':>10} {'Recall':>10} "
            f"{'F1':>8} {'Coverage':>10}"
        )
        print("─" * 65)

    thresh_results = []
    for thresh in [0.50, 0.55, 0.60, 0.65,
                   0.70, 0.75, 0.80, 0.85, 0.90]:
        confident = (ai_probs >= thresh) | (probs[:, 0] >= thresh)
        if confident.sum() == 0:
            continue
        pred_t    = (ai_probs >= thresh).astype(int)
        p_c       = pred_t[confident]
        l_c       = y_true[confident]
        a = float(accuracy_score(l_c, p_c))
        p = float(precision_score(l_c, p_c, zero_division=0))
        r = float(recall_score(l_c, p_c, zero_division=0))
        f = float(f1_score(l_c, p_c, zero_division=0))
        c = float(confident.mean())
        thresh_results.append({
            "threshold": thresh,
            "accuracy":  a,
            "precision": p,
            "recall":    r,
            "f1":        f,
            "coverage":  c,
        })
        if verbose:
            print(
                f"  {thresh:>8.2f}   {a:>8.4f}   {p:>8.4f}   "
                f"{r:>8.4f}  {f:>6.4f}   {c:>8.2%}"
            )

    metrics["threshold_analysis"] = thresh_results

    # ── Confidence distribution ────────────────────────────
    max_conf = probs.max(axis=1)
    is_human = y_true == 0
    is_ai    = y_true == 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(
        ai_probs[is_human], bins=40,
        color="green", alpha=0.7, edgecolor="black",
    )
    axes[0].set_title("P(AI) for True Human\n(want: mostly low)")
    axes[0].axvline(0.5, color="red", linestyle="--")
    axes[0].set_xlabel("P(AI)")

    axes[1].hist(
        ai_probs[is_ai], bins=40,
        color="orange", alpha=0.7, edgecolor="black",
    )
    axes[1].set_title("P(AI) for True AI\n(want: mostly high)")
    axes[1].axvline(0.5, color="red", linestyle="--")
    axes[1].set_xlabel("P(AI)")

    plt.suptitle("P(AI) Score Distributions", fontweight="bold")
    plt.tight_layout()
    if save_dir:
        plt.savefig(save_dir / "ai_prob_distributions.png", dpi=150)
    plt.show()

    metrics["human_mean_ai_prob"] = float(ai_probs[is_human].mean())
    metrics["ai_mean_ai_prob"]    = float(ai_probs[is_ai].mean())

    if verbose:
        print(f"\nP(AI) direction check:")
        print(
            f"  True Human — mean P(AI): "
            f"{metrics['human_mean_ai_prob']:.3f}  (want < 0.30)"
        )
        print(
            f"  True AI    — mean P(AI): "
            f"{metrics['ai_mean_ai_prob']:.3f}  (want > 0.70)"
        )

    # ── Save metrics JSON ──────────────────────────────────
    if save_dir:
        out = {k: v for k, v in metrics.items()
               if k != "threshold_analysis"}
        out["threshold_analysis"] = thresh_results
        json.dump(
            out,
            open(save_dir / "ai_detection_metrics.json", "w"),
            indent=2,
        )
        print(f"\n�� Metrics saved → {save_dir}/ai_detection_metrics.json")

    return metrics


def per_source_breakdown(
    y_true:   np.ndarray,
    y_pred:   np.ndarray,
    probs:    np.ndarray,
    sources:  np.ndarray,
    verbose:  bool = True,
) -> dict:
    """
    Per-source accuracy and confidence breakdown.
    Useful for understanding which AI sources the model
    is most/least confident about.

    Args:
        y_true:   True binary labels
        y_pred:   Predicted labels
        probs:    Softmax probabilities (N, 2)
        sources:  Array of source names per sample
        verbose:  Print breakdown table
    """
    unique_sources = np.unique(sources)
    breakdown      = {}

    if verbose:
        print("\nPer-Source Breakdown:")
        print(
            f"{'Source':<25} {'N':>6} {'Accuracy':>10} "
            f"{'Mean P(AI)':>12} {'Uncertain%':>12}"
        )
        print("─" * 70)

    for src in unique_sources:
        mask    = sources == src
        n       = int(mask.sum())
        acc     = float(accuracy_score(y_true[mask], y_pred[mask]))
        mean_ai = float(probs[mask, 1].mean())
        uncert  = float((probs[mask].max(axis=1) < 0.60).mean())

        breakdown[src] = {
            "n":           n,
            "accuracy":    acc,
            "mean_ai_prob":mean_ai,
            "uncertain_pct":uncert,
        }

        if verbose:
            print(
                f"  {src:<23}  {n:>6}  {acc:>9.4f}  "
                f"{mean_ai:>11.3f}  {uncert:>11.2%}"
            )

    return breakdown