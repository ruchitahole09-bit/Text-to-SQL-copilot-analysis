import os
import pandas as pd
from sqlalchemy import inspect, text
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.guardrails import validate_and_sanitize_sql, SQLGuardrailError


def build_optimized_schema_context(engine) -> str:
    inspector = inspect(engine)
    sections = []
    with engine.connect() as conn:
        for table in ["orders", "customers", "sellers", "products"]:
            if table not in inspector.get_table_names():
                continue
            cols = inspector.get_columns(table)
            col_str = ", ".join([f"{c['name']} ({c['type']})" for c in cols])
            sample_rows = conn.execute(text(f"SELECT * FROM {table} LIMIT 2")).fetchall()
            sections.append(f"Table `{table}`:\n  Columns: {col_str}\n  Sample rows: {sample_rows}")

    relationships = (
        "Join Relationships:\n"
        "- orders.customer_id = customers.customer_id\n"
        "- orders.seller_id = sellers.seller_id\n"
        "- orders.product_id = products.product_id"
    )
    return "\n\n".join(sections) + "\n\n" + relationships


class TextToSQLCopilot:
    def __init__(self, engine, model_name: str = "gpt-4o-mini"):
        self.engine = engine
        self.dialect = engine.dialect.name.upper()
        self.schema_context = build_optimized_schema_context(engine)
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.llm = ChatOpenAI(model=model_name, temperature=0, api_key=self.api_key) if self.api_key else None

    def _offline_sql_generator(self, question: str) -> str:
        q = question.lower()
        if "state" in q and "seller" in q:
            return """
            SELECT s.seller_state, COUNT(o.order_id) AS total_orders,
                   ROUND(SUM(o.revenue), 2) AS total_revenue,
                   ROUND(AVG(o.is_late) * 100, 2) AS late_rate_pct
            FROM orders o JOIN sellers s ON o.seller_id = s.seller_id
            GROUP BY s.seller_state ORDER BY total_revenue DESC LIMIT 10
            """
        if "state" in q or "region" in q or "city" in q:
            return """
            SELECT c.customer_state, COUNT(o.order_id) AS total_orders,
                   ROUND(SUM(o.revenue), 2) AS total_revenue,
                   ROUND(AVG(o.delivery_days), 1) AS avg_delivery_days
            FROM orders o JOIN customers c ON o.customer_id = c.customer_id
            GROUP BY c.customer_state ORDER BY total_revenue DESC LIMIT 10
            """
        if "seller" in q:
            return """
            SELECT s.seller_id, s.seller_state, COUNT(o.order_id) AS total_orders,
                   ROUND(SUM(o.revenue), 2) AS total_revenue,
                   ROUND(AVG(o.is_late) * 100, 2) AS late_rate_pct
            FROM orders o JOIN sellers s ON o.seller_id = s.seller_id
            GROUP BY s.seller_id, s.seller_state ORDER BY total_orders DESC LIMIT 10
            """
        if "month" in q or "trend" in q:
            return """
            SELECT order_month, COUNT(order_id) AS total_orders,
                   ROUND(SUM(revenue), 2) AS monthly_revenue,
                   ROUND(AVG(is_late) * 100, 2) AS late_rate_pct
            FROM orders GROUP BY order_month ORDER BY order_month ASC LIMIT 24
            """
        if "late" in q or "delay" in q:
            return """
            SELECT p.category, COUNT(o.order_id) AS total_orders,
                   SUM(o.is_late) AS late_orders,
                   ROUND(AVG(o.is_late) * 100, 2) AS late_rate_pct
            FROM orders o JOIN products p ON o.product_id = p.product_id
            GROUP BY p.category ORDER BY late_rate_pct DESC LIMIT 10
            """
        return """
        SELECT p.category, COUNT(o.order_id) AS total_orders,
               ROUND(SUM(o.revenue), 2) AS total_revenue,
               ROUND(AVG(o.revenue), 2) AS avg_order_value
        FROM orders o JOIN products p ON o.product_id = p.product_id
        GROUP BY p.category ORDER BY total_revenue DESC LIMIT 10
        """

    def generate_sql(self, question: str, error_feedback: str = "", use_optimized_schema: bool = True) -> str:
        if not self.llm:
            return self._offline_sql_generator(question)

        schema_text = (
            self.schema_context
            if use_optimized_schema
            else "Tables: orders, customers, sellers, products"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                f"You are a senior {self.dialect} Data Analyst. Convert the user's business question into a single "
                "valid, read-only SELECT query.\n"
                "Strict Rules:\n"
                "1. Output ONLY raw SQL. No markdown backticks, no comments, no explanations.\n"
                "2. Only use SELECT or WITH (CTE). Never modify data.\n"
                "3. Always qualify column names with table aliases when joining tables.\n"
                "4. Round decimal metrics to 2 decimal places using ROUND(..., 2).\n\n"
                f"Schema Context:\n{schema_text}"
            )),
            ("human", "Business Question: {question}\n{retry_instruction}")
        ])

        retry_instruction = (
            f"IMPORTANT: Your previous SQL attempt failed with database error: `{error_feedback}`. "
            "Fix the syntax, table alias, or column name and return corrected SQL."
            if error_feedback else ""
        )

        chain = prompt | self.llm
        response = chain.invoke({"question": question, "retry_instruction": retry_instruction})
        return response.content.strip()

    def generate_summary(self, question: str, df: pd.DataFrame) -> str:
        if df.empty:
            return "The query executed safely, but no records matched your criteria."

        if not self.llm:
            first_row = ", ".join([f"{k}: {v}" for k, v in df.iloc[0].to_dict().items()])
            return f"Query returned {len(df)} rows. Top record -> {first_row}."

        prompt = ChatPromptTemplate.from_messages([
            ("system", "Summarize the SQL query result in 2-3 clear, plain-English sentences for a non-technical business manager."),
            ("human", "Question: {question}\nResults Table:\n{table_md}")
        ])
        chain = prompt | self.llm
        return chain.invoke({"question": question, "table_md": df.head(15).to_markdown(index=False)}).content.strip()

    def ask(self, question: str, max_retries: int = 2, use_optimized_schema: bool = True) -> dict:
        error_feedback = ""
        last_error = ""
        raw_sql = ""
        safe_sql = ""

        for attempt in range(1, max_retries + 2):
            try:
                raw_sql = self.generate_sql(
                    question,
                    error_feedback=error_feedback,
                    use_optimized_schema=use_optimized_schema
                )
                safe_sql = validate_and_sanitize_sql(raw_sql, max_rows=100)

                with self.engine.connect() as conn:
                    df = pd.read_sql_query(text(safe_sql), conn)

                summary = self.generate_summary(question, df)
                return {
                    "success": True,
                    "sql": safe_sql,
                    "data": df,
                    "summary": summary,
                    "attempts": attempt,
                }
            except SQLGuardrailError as ge:
                return {
                    "success": False,
                    "sql": raw_sql,
                    "error": f"Security Guardrail Triggered: {ge}",
                    "attempts": attempt,
                }
            except Exception as db_err:
                last_error = str(db_err)
                error_feedback = last_error

        return {
            "success": False,
            "sql": safe_sql or raw_sql,
            "error": f"Query failed after {max_retries + 1} attempts: {last_error}",
            "attempts": max_retries + 1,
        }
