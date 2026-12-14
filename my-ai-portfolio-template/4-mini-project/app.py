import hashlib
import json
import os
from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq


REQUIRED_COLUMNS = {"txn_date", "narration", "debit", "credit", "balance"}
CATEGORIES = {"Food", "Rent", "Shopping", "Salary", "Transfer", "EMI", "Other"}
BATCH_SIZE = 50
LOW_CONFIDENCE_THRESHOLD = 0.65
MODEL = "llama-3.3-70b-versatile"


def load_transactions(file_bytes: bytes) -> pd.DataFrame:
    try:
        transactions = pd.read_csv(BytesIO(file_bytes))
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded file is empty or does not contain a CSV header.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError("The uploaded file could not be read as a valid CSV.") from exc

    transactions.columns = [str(column).strip() for column in transactions.columns]
    if transactions.columns.duplicated().any():
        raise ValueError("The CSV contains duplicate column names.")

    missing_columns = REQUIRED_COLUMNS - set(transactions.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required column(s): {missing}.")
    if transactions.empty:
        raise ValueError("The CSV has headers but contains no transaction rows.")

    for column in ("debit", "credit"):
        raw_values = transactions[column]
        non_empty_values = raw_values.notna() & raw_values.astype(str).str.strip().ne("")
        parsed_values = pd.to_numeric(raw_values.replace(r"^\s*$", pd.NA, regex=True), errors="coerce")
        invalid_values = non_empty_values & parsed_values.isna()
        if invalid_values.any():
            row_number = int(invalid_values[invalid_values].index[0]) + 2
            raise ValueError(f"Column '{column}' must contain numeric amounts (invalid value on CSV row {row_number}).")
        if (parsed_values.dropna() < 0).any():
            raise ValueError(f"Column '{column}' cannot contain negative amounts.")
        transactions[column] = parsed_values

    has_debit = transactions["debit"].notna()
    has_credit = transactions["credit"].notna()
    invalid_amount_rows = has_debit.eq(has_credit)
    if invalid_amount_rows.any():
        row_number = int(invalid_amount_rows[invalid_amount_rows].index[0]) + 2
        raise ValueError(
            f"Each transaction must have exactly one of debit or credit, not both or neither "
            f"(invalid transaction on CSV row {row_number})."
        )

    transactions["txn_date"] = pd.to_datetime(transactions["txn_date"], errors="coerce")
    invalid_dates = transactions["txn_date"].isna()
    if invalid_dates.any():
        row_number = int(invalid_dates[invalid_dates].index[0]) + 2
        raise ValueError(f"Column 'txn_date' contains an invalid or empty date (CSV row {row_number}).")

    transactions["narration"] = transactions["narration"].fillna("").astype(str).str.strip()
    empty_narrations = transactions["narration"].eq("")
    if empty_narrations.any():
        row_number = int(empty_narrations[empty_narrations].index[0]) + 2
        raise ValueError(f"Column 'narration' cannot be empty (CSV row {row_number}).")

    transactions["balance"] = pd.to_numeric(transactions["balance"], errors="coerce")
    invalid_balances = transactions["balance"].isna()
    if invalid_balances.any():
        row_number = int(invalid_balances[invalid_balances].index[0]) + 2
        raise ValueError(f"Column 'balance' must contain numeric values (invalid value on CSV row {row_number}).")

    return transactions.reset_index(drop=True)


def categorize_batch(client: Groq, batch: pd.DataFrame) -> list[dict]:
    records = [
        {"txn_index": int(index), "narration": row["narration"]}
        for index, row in batch.iterrows()
    ]
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Categorize bank transaction narrations. Return a JSON object with a "
                    '"transactions" array. Each array item must have exactly txn_index (integer), '
                    "category (one of Food, Rent, Shopping, Salary, Transfer, EMI, Other), and "
                    "confidence (number from 0 to 1). Food includes groceries and restaurants; "
                    "Transfer includes person-to-person transfers, refunds, and deposits. Use Other "
                    "when the narration does not clearly fit another category. Preserve every "
                    "provided txn_index exactly once."
                ),
            },
            {"role": "user", "content": json.dumps({"transactions": records})},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Groq returned an empty categorization response.")
    try:
        result = json.loads(content)
        classifications = result["transactions"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("Groq returned categorization data in an unexpected JSON format.") from exc

    if not isinstance(classifications, list):
        raise ValueError("Groq returned categorization data in an unexpected JSON format.")

    expected_indexes = {record["txn_index"] for record in records}
    seen_indexes = set()
    validated = []
    for item in classifications:
        try:
            txn_index = item["txn_index"]
            category = item["category"]
            confidence = float(item["confidence"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Groq returned a transaction without valid index, category, or confidence.") from exc

        if not isinstance(txn_index, int) or txn_index not in expected_indexes or txn_index in seen_indexes:
            raise ValueError("Groq returned missing, duplicate, or unexpected transaction indexes.")
        if category not in CATEGORIES or not 0 <= confidence <= 1:
            raise ValueError("Groq returned an unsupported category or out-of-range confidence.")
        seen_indexes.add(txn_index)
        validated.append(
            {"txn_index": txn_index, "category": category, "confidence": confidence}
        )

    if seen_indexes != expected_indexes:
        raise ValueError("Groq did not return a category for every transaction in the batch.")
    return validated


def categorize_transactions(client: Groq, transactions: pd.DataFrame) -> pd.DataFrame:
    results = []
    for start in range(0, len(transactions), BATCH_SIZE):
        batch = transactions.iloc[start : start + BATCH_SIZE]
        results.extend(categorize_batch(client, batch))
    return pd.DataFrame(results).sort_values("txn_index").reset_index(drop=True)


def monthly_summary(transactions: pd.DataFrame) -> pd.DataFrame:
    monthly = transactions.assign(month=transactions["txn_date"].dt.to_period("M").astype(str))
    summary = monthly.groupby("month", as_index=False).agg(
        income=("credit", "sum"),
        spending=("debit", "sum"),
    )
    summary["savings"] = summary["income"] - summary["spending"]
    return summary


def generate_insight(client: Groq, summary: pd.DataFrame, categories: pd.DataFrame) -> str:
    insight_data = summary.to_dict(orient="records")
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.4,
        messages=[
            {
                "role": "system",
                "content": (
                    "Write one concise, plain-language monthly spending insight using only the "
                    "provided monthly totals and top spending categories. Mention notable changes "
                    "or the highest-spending category when supported. Do not invent causes or "
                    "financial advice. Return plain text without markdown."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "monthly_totals": insight_data,
                        "top_spending_categories": categories.to_dict(orient="records"),
                    }
                ),
            },
        ],
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("Groq returned an empty monthly insight.")
    return content.strip()


def highlight_low_confidence(row: pd.Series) -> list[str]:
    if row["confidence"] < LOW_CONFIDENCE_THRESHOLD:
        return ["background-color: #fff3cd; color: #664d03"] * len(row)
    return [""] * len(row)


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Transaction Insights", page_icon="💳", layout="wide")
    st.title("Bank Transaction Insights")
    st.caption("Upload a bank statement CSV to review transactions, monthly cash flow, and AI categories.")

    uploaded_file = st.file_uploader("Upload transaction CSV", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV with txn_date, narration, debit, credit, and balance columns to get started.")
        return

    file_bytes = uploaded_file.getvalue()
    try:
        transactions = load_transactions(file_bytes)
    except ValueError as exc:
        st.error(str(exc))
        return

    signature = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state.get("file_signature") != signature:
        st.session_state["file_signature"] = signature
        st.session_state.pop("categorized", None)
        st.session_state.pop("insight", None)

    st.subheader("CSV preview")
    st.dataframe(transactions, use_container_width=True, hide_index=True)

    summary = monthly_summary(transactions)
    st.subheader("Monthly income, spending & savings")
    st.dataframe(
        summary.style.format(
            {"income": "{:,.2f}", "spending": "{:,.2f}", "savings": "{:,.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.warning("Add GROQ_API_KEY to a .env file in this folder (or your environment) to enable AI features.")
        return

    if st.button("Categorize transactions and write insight", type="primary"):
        client = Groq(api_key=api_key)
        st.session_state.pop("insight", None)
        try:
            with st.spinner("Categorizing transactions with Groq..."):
                st.session_state["categorized"] = categorize_transactions(client, transactions)
        except APIError as exc:
            st.error(f"Groq categorization failed: {exc}")
        except ValueError as exc:
            st.error(f"Could not validate Groq's categorization response: {exc}")
        else:
            categorized = st.session_state["categorized"]
            categorized_transactions = transactions.assign(txn_index=range(len(transactions))).merge(
                categorized, on="txn_index", validate="one_to_one"
            )
            category_monthly = (
                categorized_transactions.loc[categorized_transactions["debit"].notna()]
                .assign(month=lambda frame: frame["txn_date"].dt.to_period("M").astype(str))
                .groupby(["month", "category"], as_index=False)["debit"]
                .sum()
                .rename(columns={"debit": "spending"})
            )
            top_categories = (
                category_monthly.groupby("category", as_index=False)["spending"]
                .sum()
                .sort_values("spending", ascending=False)
                .head(5)
                .to_dict(orient="records")
            )
            try:
                with st.spinner("Writing monthly insight..."):
                    st.session_state["insight"] = generate_insight(
                        client,
                        summary,
                        pd.DataFrame(top_categories),
                    )
            except APIError as exc:
                st.error(f"Groq monthly insight failed: {exc}")
            except ValueError as exc:
                st.error(f"Could not generate the monthly insight: {exc}")

    categorized = st.session_state.get("categorized")
    if categorized is None:
        return

    categorized_transactions = transactions.assign(txn_index=range(len(transactions))).merge(
        categorized, on="txn_index", validate="one_to_one"
    )
    insight = st.session_state.get("insight")
    if insight:
        st.subheader("Monthly spending insight")
        st.info(insight)

    st.subheader("Categorized transactions")
    st.caption(
        f"Rows below {LOW_CONFIDENCE_THRESHOLD:.0%} confidence are highlighted for manual review."
    )
    display_columns = [
        "txn_index",
        "txn_date",
        "narration",
        "debit",
        "credit",
        "category",
        "confidence",
    ]
    st.dataframe(
        categorized_transactions[display_columns]
        .style.apply(highlight_low_confidence, axis=1)
        .format({"debit": "{:,.2f}", "credit": "{:,.2f}", "confidence": "{:.0%}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Monthly spending by category")
    chart_data = (
        categorized_transactions.loc[categorized_transactions["debit"].notna()]
        .assign(month=lambda frame: frame["txn_date"].dt.to_period("M").astype(str))
        .groupby(["month", "category"], as_index=False)["debit"]
        .sum()
        .rename(columns={"debit": "spending"})
    )
    if chart_data.empty:
        st.info("There are no debit transactions to chart.")
    else:
        figure = px.bar(
            chart_data,
            x="month",
            y="spending",
            color="category",
            barmode="stack",
            labels={"month": "Month", "spending": "Spending"},
        )
        st.plotly_chart(figure, use_container_width=True)

    csv_data = categorized_transactions.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download categorized CSV",
        data=csv_data,
        file_name="categorized_transactions.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
