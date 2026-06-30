import json
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay
)
from statsmodels.stats.proportion import proportion_confint

from utils.data_classes import ModelArgs, MetricArgs, DataArgs

logger = logging.getLogger(__name__)


def intervals_with_wilson(n_success, n_trials, alpha=0.05):
    if n_success > 0:
        low, high = proportion_confint(count=n_success, nobs=n_trials, alpha=alpha, method="wilson")
    else:
        low, high = 0.0, 0.00
    return low, high

def metrics_with_wilson(y_pred, y_true, alpha):
    tn, fp, fn, tp = confusion_matrix(y_true=y_true, y_pred=y_pred).ravel()

    n_predicted_positives = tp + fp
    prec_lower, prec_upper = intervals_with_wilson(n_success=tp, n_trials=n_predicted_positives, alpha=alpha)

    n_actual_positives = tp + fn
    rec_lower, rec_upper = intervals_with_wilson(n_success=tp, n_trials=n_actual_positives, alpha=alpha)

    n_actual_negatives = tn + fp
    specificity = tn / n_actual_negatives if n_actual_negatives > 0 else 0.0
    spec_lower, spec_upper = intervals_with_wilson(n_success=tn, n_trials=n_actual_negatives, alpha=0.05)

    n_total = tn + fp + fn + tp
    acc_lower, acc_upper = intervals_with_wilson(n_success=(tp+tn), n_trials=n_total, alpha=0.05)

    metrics = {
        'precision':   {'score': precision_score(y_true, y_pred),  'lower': prec_lower,  'upper': prec_upper},
        'recall':      {'score': recall_score(y_true, y_pred),     'lower': rec_lower,   'upper': rec_upper},
        'specificity': {'score': specificity,                       'lower': spec_lower,  'upper': spec_upper},
        'accuracy':    {'score': accuracy_score(y_true, y_pred),   'lower': acc_lower,   'upper': acc_upper},
        'f1': f1_score(y_true, y_pred),
        'tp': int(tp), 'fp': int(fp),
        'tn': int(tn), 'fn': int(fn),
    }
    return metrics


def plot_confusion_matrix(y_true, y_pred, classes=None):
    titles_options = [
        ("Confusion matrix, without normalization", None),
        ("Normalized confusion matrix", "true"),
    ]
    for title, normalize in titles_options:
        disp = ConfusionMatrixDisplay.from_predictions(
            y_true=y_true,
            y_pred=y_pred,
            display_labels=classes,
            cmap=plt.cm.Blues,
            normalize=normalize,
        )
        disp.ax_.set_title(title)
        print(title)
        print(disp.confusion_matrix)
    plt.show()


def save_transformed_predictions(transformed_predictions, path):
    df = pd.DataFrame(transformed_predictions, columns=["video_id", "y_pred"])
    df.to_csv(path, index=False, encoding="utf-8")


def save_metrics_json(results: dict, run_dir: str):
    path = os.path.join(run_dir, "metrics.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def transform_prediction(raw_ans, run_dir: str):
    def parse_answer(text):
        text = text.lower()
        if "final answer:" in text:
            final_answer = text.split("final answer:")[-1]
            return 1 if "yes" in final_answer else 0
        else:
            return 1 if text.startswith("yes") else 0

    transformed_predictions = [
        (video_id, parse_answer(raw))
        for video_id, raw in raw_ans
    ]
    save_transformed_predictions(transformed_predictions, os.path.join(run_dir, "transformed_predictions.csv"))
    return transformed_predictions


def calculate_metrics(model_args: ModelArgs, metrics_args: MetricArgs, data_args: DataArgs, run_dir: str):
    df_y_true = pd.read_csv(metrics_args.y_true_path, sep=',')
    df_y_true = df_y_true.head(data_args.max_n) if data_args.max_n else df_y_true
    y_true = df_y_true['ground_truth'].to_numpy().tolist()

    df_y_pred = pd.read_csv(os.path.join(run_dir, "transformed_predictions.csv"), sep=',')
    y_pred = df_y_pred['y_pred'].to_numpy().tolist()

    if metrics_args.use_wilson_score:
        results = metrics_with_wilson(y_pred=y_pred, y_true=y_true, alpha=0.05)
        logger.info(
            f"Precision {results['precision']['score']:.2f} (IC [{results['precision']['lower']:.2f}, {results['precision']['upper']:.2f}])  "
            f"Recall {results['recall']['score']:.2f} (IC [{results['recall']['lower']:.2f}, {results['recall']['upper']:.2f}])  "
            f"Specificity {results['specificity']['score']:.2f}  "
            f"Accuracy {results['accuracy']['score']:.2f}  "
            f"F1 {results['f1']:.2f}"
        )
        save_metrics_json(results, run_dir)

    if metrics_args.use_confusion_matrix:
        plot_confusion_matrix(y_true=y_true, y_pred=y_pred, classes=None)

    df_pred_raw = pd.read_csv(os.path.join(run_dir, "raw_predictions.csv"), sep=',')
    df_pred_raw.rename(columns={'y_pred': 'y_pred_raw'}, inplace=True)
    df = pd.merge(left=df_y_true, right=df_y_pred, on="video_id", how="inner")
    df = pd.merge(left=df, right=df_pred_raw, on="video_id", how="inner")

    df_fp = df[(df.y_pred == 1) & (df.ground_truth == 0)].copy()
    df_fp['thumb'] = df_fp['thumbnail_path'].apply(lambda p: f'<img src="{p}" width="160">')
    html_path = os.path.join(run_dir, "false_positives.html")
    df_fp[['thumb', 'title', 'video_description', 'y_pred', 'y_pred_raw', 'ground_truth']].to_html(html_path, escape=False)
