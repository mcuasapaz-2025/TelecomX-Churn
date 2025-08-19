
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay

def plot_roc_pr(y_true, y_prob, out_path_prefix):
    fig1 = plt.figure()
    RocCurveDisplay.from_predictions(y_true, y_prob)
    fig1.savefig(f"{out_path_prefix}_roc.png", bbox_inches="tight")
    fig2 = plt.figure()
    PrecisionRecallDisplay.from_predictions(y_true, y_prob)
    fig2.savefig(f"{out_path_prefix}_pr.png", bbox_inches="tight")

def plot_confusion(y_true, y_pred, out_path):
    fig = plt.figure()
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    fig.savefig(out_path, bbox_inches="tight")
