import os
import streamlit as st
import plotly.express as px
from src.db_setup import bootstrap_database
from src.copilot_engine import TextToSQLCopilot

st.set_page_config(page_title="Text-to-SQL Analytics Copilot", page_icon="ðŸ“Š", layout="wide")
st.title("Text-to-SQL Analytics Copilot")
st.markdown("Ask business questions in plain English. Get validated SQL, interactive charts, and plain-English insights.")


@st.cache_resource
def load_engine():
    return bootstrap_database()


engine = load_engine()

with st.sidebar:
    st.header("Settings & Guardrails")
    api_key = st.text_input(
        "OpenAI API Key (optional)",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Leave blank to test using built-in offline SQL mode."
    )
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    st.subheader("Active Safety Guardrails")
    st.success(
        "- Read-Only (`SELECT` / `WITH` only)\n"
        "- DDL/DML Commands Blocked\n"
        "- Auto `LIMIT 100` Row Cap\n"
        "- Automatic SQL Error Retry (up to 2x)"
    )

    copilot = TextToSQLCopilot(engine)
    with st.expander("Inspect Database Schema"):
        st.code(copilot.schema_context, language="sql")

presets = [
    "Custom question...",
    "What is the total revenue and order count by product category?",
    "Show the top 10 customer states by total revenue and average delivery days",
    "Which product categories have the highest late delivery rate?",
    "Show the monthly revenue and late delivery trend",
    "Which sellers have the highest number of fulfilled orders?"
]

choice = st.selectbox("Sample Business Questions:", presets)
question = st.text_input(
    "Ask a question about your e-commerce data:",
    value="" if choice == "Custom question..." else choice,
    placeholder="e.g., Compare revenue and late rate by customer state"
)

if st.button("Generate & Run SQL", type="primary") and question.strip():
    copilot = TextToSQLCopilot(engine)
    with st.spinner("Translating question to validated SQL..."):
        res = copilot.ask(question)

    if not res["success"]:
        st.error(res["error"])
        if result_sql := res.get("sql"):
            st.code(result_sql, language="sql")
    else:
        st.info(f"Query succeeded on attempt #{res['attempts']}")
        st.subheader("Plain-English Summary")
        st.write(res["summary"])

        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Generated SQL (Guardrail-Verified)")
            st.code(res["sql"], language="sql")

        with right_col:
            st.subheader("Query Output")
            df = res["data"]
            st.dataframe(df, use_container_width=True)

        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(exclude="number").columns.tolist()
        if len(df) > 1 and num_cols and cat_cols:
            st.subheader("Auto-Generated Chart")
            x_col = cat_cols[0]
            y_col = num_cols[0]
            if "month" in x_col.lower() or "date" in x_col.lower():
                fig = px.line(df, x=x_col, y=y_col, markers=True, title=f"{y_col} over {x_col}")
            else:
                fig = px.bar(df, x=x_col, y=y_col, text_auto=True, title=f"{y_col} by {x_col}")
            st.plotly_chart(fig, use_container_width=True)
