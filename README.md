# Customer Churn Analysis

Which telecom customers leave, what does it cost, and who should the company contact first?

![Churn by time with the company](reports/churn_by_tenure.png)

## Findings

- **26.5% of 7,043 customers left**, taking 30.5% of monthly revenue with them.
- **Contract type stands out.** 42.7% of month-to-month customers left, compared with 2.8% on two-year contracts.
- **The first six months are the riskiest.** 52.9% of customers in that period left.
- **One segment stands out:** month-to-month fiber customers without tech support. They account for 63% of the monthly revenue lost.

## Recommendation

Contact new month-to-month fiber customers first, and test an offer of tech support or a longer contract. Run it as a controlled trial: this data shows patterns, not proof of cause.

## Risk model

A random forest scored **0.843 ROC AUC** on 1,409 customers it had not seen (0.5 is guessing). Contacting the 20% it rates as riskiest would reach **50.5% of the customers who left**. Logistic regression was almost as good, so it is a sensible choice if easy explanation matters more.

## How it works

1. Clean the data with Pandas. Eleven new customers had a blank total, which is set to 0.
2. Load it into SQLite and answer the business questions in [`sql/analysis.sql`](sql/analysis.sql).
3. Compare models with cross-validation, then test the best one once on unseen customers.

## Run it

```
pip install -r requirements.txt
python analyze.py
python -m pytest
```

## Limits

The data is IBM's sample dataset for a fictional company. It is a single snapshot, so it cannot show when customers leave or whether an offer would work.

**Tools:** SQL, Python, Pandas, scikit-learn, Matplotlib
**Data:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)
