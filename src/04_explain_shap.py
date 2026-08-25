"""Stage 4a: SHAP feature-attribution explanations (baseline explainability).

Usage:
    python 04_explain_shap.py [--model logreg] [--n-examples 5]

Uses shap.LinearExplainer, which is exact (not sampling-based) for linear
models like logistic regression. Saves per-example attributions for a
handful of test predictions plus a global summary plot, so they can be
compared against the argumentation-based explanations in
explain_argumentation.py.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from utils import RESULTS_DIR, load_model, load_processed_split, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg"], default="logreg",
                         help="LinearExplainer requires a linear model; RF support is a stretch goal.")
    parser.add_argument("--n-examples", type=int, default=5)
    args = parser.parse_args()

    X_train, _, _ = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")

    model = load_model(f"baseline_{args.model}")
    explainer = shap.LinearExplainer(model, X_train)
    shap_values = explainer.shap_values(X_test)

    examples = []
    for i in range(min(args.n_examples, len(X_test))):
        row = X_test.iloc[i]
        contributions = sorted(
            zip(X_test.columns, shap_values[i]), key=lambda kv: abs(kv[1]), reverse=True
        )
        examples.append({
            "index": int(X_test.index[i]),
            "true_label": int(y_test.iloc[i]),
            "predicted_proba": float(model.predict_proba(row.to_frame().T)[0, 1]),
            "race": "African-American" if prot_test.iloc[i] == 1 else "Caucasian",
            "base_value": float(explainer.expected_value),
            "feature_contributions": [
                {"feature": f, "value": float(row[f]), "shap_value": float(v)}
                for f, v in contributions
            ],
        })

    save_json(
        {"model": args.model, "examples": examples},
        RESULTS_DIR / "explain_shap" / f"{args.model}_examples.json",
    )

    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "explain_shap" / f"{args.model}_summary.png", dpi=150)

    print(f"Saved SHAP explanations for {len(examples)} examples to results/explain_shap/")


if __name__ == "__main__":
    main()
