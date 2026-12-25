"""Load the churn data into SQLite, answer business questions in SQL, then score customers by risk."""
import json
import re
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"
BLUE, INK, MUTED = "#257de0", "#1f1f1e", "#6b6a66"


def load_customers(path=ROOT / "data" / "telco_churn.csv"):
    df = pd.read_csv(path)
    # customerID -> customer_id, SeniorCitizen -> senior_citizen, and so on
    df.columns = [re.sub(r"(?<=[a-z])(?=[A-Z])", "_", c).lower() for c in df.columns]
    # 11 brand-new customers (tenure 0) have a blank total: they have not been billed yet
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce").fillna(0)
    df["churned"] = (df.pop("churn") == "Yes").astype(int)
    return df


def run_queries(df):
    text = (ROOT / "sql" / "analysis.sql").read_text()
    parts = re.split(r"-- name: (\w+)\n", text)[1:]
    with sqlite3.connect(":memory:") as con:
        df.to_sql("customers", con, index=False)
        return {name: pd.read_sql(sql, con) for name, sql in zip(parts[::2], parts[1::2])}


def train_models(df):
    X, y = df.drop(columns=["customer_id", "churned"]), df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    numeric = ["tenure", "monthly_charges", "total_charges"]
    categorical = [c for c in X if c not in numeric]

    def pipeline(model):
        prep = make_column_transformer(
            (StandardScaler(), numeric), (OneHotEncoder(handle_unknown="ignore"), categorical))
        return make_pipeline(prep, model)

    candidates = {
        "Baseline (no skill)": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Random forest": RandomForestClassifier(300, min_samples_leaf=10, random_state=42, n_jobs=-1),
    }
    cv = {n: cross_val_score(pipeline(m), X_train, y_train, cv=5, scoring="roc_auc").mean()
          for n, m in candidates.items()}
    best = max(cv, key=cv.get)  # chosen on training folds only; the test set is used once, below
    model = pipeline(candidates[best]).fit(X_train, y_train)
    risk = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)
    top = risk.nlargest(int(len(risk) * 0.2)).index
    return {
        "cv_roc_auc": {k: round(float(v), 3) for k, v in cv.items()},
        "chosen_model": best,
        "test_customers": len(y_test),
        "test_roc_auc": round(roc_auc_score(y_test, risk), 3),
        "test_average_precision": round(average_precision_score(y_test, risk), 3),
        "test_churn_rate_pct": round(100 * y_test.mean(), 1),
        "top20_churn_rate_pct": round(100 * y_test[top].mean(), 1),
        "top20_share_of_churners_pct": round(100 * y_test[top].sum() / y_test.sum(), 1),
    }


def bar_chart(data, label, title, filename):
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(data) + 1.4), dpi=150)
    bars = ax.barh(data[label], data["churn_rate_pct"], color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="%.1f%%", padding=5, color=INK)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", color=INK, fontweight="bold", pad=12)
    ax.set_xlim(0, data["churn_rate_pct"].max() * 1.15)
    ax.xaxis.set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / filename)
    plt.close(fig)


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load_customers()
    tables = run_queries(df)
    for name, table in tables.items():
        print(f"\n{name}\n{table.to_string(index=False)}")
    bar_chart(tables["churn_by_contract"], "contract", "Churn is highest on month-to-month contracts", "churn_by_contract.png")
    bar_chart(tables["churn_by_tenure"], "tenure_band", "Customers leave early: churn rate by time with the company",
              "churn_by_tenure.png")
    results = train_models(df)
    (REPORTS / "model_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nmodel\n" + json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
