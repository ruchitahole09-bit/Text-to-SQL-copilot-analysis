import re
import sqlparse

FORBIDDEN_DDL_DML = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
    "CREATE", "REPLACE", "GRANT", "REVOKE", "EXEC", "EXECUTE",
    "ATTACH", "DETACH", "PRAGMA", "VACUUM", "INTO", "MERGE", "CALL"
}


class SQLGuardrailError(Exception):
    pass


def validate_and_sanitize_sql(raw_sql: str, max_rows: int = 100) -> str:
    if not raw_sql or not raw_sql.strip():
        raise SQLGuardrailError("Empty SQL query generated.")

    cleaned = re.sub(r"^```(?:sql)?\s*|\s*```$", "", raw_sql.strip(), flags=re.IGNORECASE).strip()

    statements = [s for s in sqlparse.parse(cleaned) if str(s).strip()]
    if len(statements) != 1:
        raise SQLGuardrailError("Blocked: Only a single read-only query is permitted.")

    stmt = statements[0]
    first_token = stmt.token_first(skip_cm=True, skip_ws=True)
    if not first_token or first_token.value.upper() not in {"SELECT", "WITH"}:
        raise SQLGuardrailError(
            f"Blocked non-read operation: Query must start with SELECT or WITH (got '{first_token.value if first_token else 'NONE'}')."
        )

    tokens = {
        tok.value.upper()
        for tok in stmt.flatten()
        if not tok.is_whitespace and tok.ttype not in (sqlparse.tokens.String.Single, sqlparse.tokens.String.Symbol)
    }
    violations = tokens.intersection(FORBIDDEN_DDL_DML)
    if violations:
        raise SQLGuardrailError(f"Blocked forbidden DDL/DML commands: {', '.join(sorted(violations))}")

    cleaned = cleaned.rstrip(";").strip()
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", cleaned, flags=re.IGNORECASE)
    if not limit_match:
        cleaned = f"{cleaned}\nLIMIT {max_rows}"
    else:
        requested_limit = int(limit_match.group(1))
        if requested_limit > max_rows:
            cleaned = re.sub(r"\bLIMIT\s+\d+\b", f"LIMIT {max_rows}", cleaned, flags=re.IGNORECASE)

    return cleaned
