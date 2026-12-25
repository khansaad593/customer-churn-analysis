from analyze import load_customers, run_queries


def test_cleaning_keeps_every_customer():
    df = load_customers()
    assert len(df) == df["customer_id"].nunique() == 7043
    assert df.isna().sum().sum() == 0
    assert set(df["churned"]) == {0, 1}


def test_sql_matches_pandas():
    df = load_customers()
    tables = run_queries(df)
    assert tables["overall"].loc[0, "churn_rate_pct"] == round(100 * df["churned"].mean(), 1)
    expected = df.groupby("contract")["churned"].mean().mul(100).round(1).to_dict()
    assert tables["churn_by_contract"].set_index("contract")["churn_rate_pct"].to_dict() == expected


def test_segments_cover_all_customers():
    tables = run_queries(load_customers())
    for name in ("churn_by_contract", "churn_by_tenure", "churn_by_payment"):
        assert tables[name]["customers"].sum() == 7043
