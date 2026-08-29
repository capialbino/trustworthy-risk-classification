"""Stage 2: train an unconstrained baseline classifier.

Usage:
    python 02_train_baseline.py [--model logreg|rf]   # omit --model to pick from a menu

No fairness, robustness, or privacy constraints -- this is the reference
point every later pillar compares against. Saves the fitted model to
models/ and its metrics to results/baseline/.
"""

import argparse

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from utils import RESULTS_DIR, get_model, load_processed_split, prompt_model_choice, save_json, save_model


def evaluate(model, X, y) -> dict:
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_prob),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default=None)
    args = parser.parse_args()
    if args.model is None:
        args.model = prompt_model_choice()

    X_train, y_train, _ = load_processed_split("train")
    X_test, y_test, _ = load_processed_split("test")

    model = get_model(args.model)
    model.fit(X_train, y_train)

    metrics = {
        "model": args.model,
        "train": evaluate(model, X_train, y_train),
        "test": evaluate(model, X_test, y_test),
    }

    model_name = f"baseline_{args.model}"
    save_model(model, model_name)
    save_json(metrics, RESULTS_DIR / "baseline" / f"{model_name}.json")
    print(f"[{args.model}] test accuracy={metrics['test']['accuracy']:.3f} "
          f"roc_auc={metrics['test']['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
