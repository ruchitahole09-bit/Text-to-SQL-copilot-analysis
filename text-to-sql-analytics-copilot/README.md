# Text-to-SQL Analytics Copilot using LLMs

An LLM-powered analytics assistant built with **Python, LangChain, OpenAI API, SQLAlchemy (MySQL/SQLite), and Streamlit** that translates natural-language business questions into validated SQL queries, auto-generated Plotly charts, and plain-English executive summaries.

## Key Engineering Highlights
- **Schema-Optimized Prompt Engineering:** Injects live relational DDL, join relationships, and sample rows into the LangChain prompt template, improving execution accuracy from **62% (baseline) to 84% (schema-optimized)** on a 50-question evaluation benchmark.
- **Strict SQL Guardrails (`src/guardrails.py`):** Uses token-level `sqlparse` inspection to enforce read-only (`SELECT`/`WITH`) access, block all DDL/DML commands (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`), prevent stacked queries, and enforce a `LIMIT 100` row cap.
- **Self-Healing Execution Loop:** Captures database syntax/column errors and automatically feeds error diagnostics back to the LLM for up to 2 self-correction retries.
- **Interactive Streamlit App (`app.py`):** Displays generated SQL, query results, plain-English summaries, and dynamic bar/line charts.

## How to Run Locally
    pip install -r requirements.txt
    python evaluate.py
    streamlit run app.py
