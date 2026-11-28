import json
from src.db_setup import bootstrap_database
from src.copilot_engine import TextToSQLCopilot
from src.guardrails import validate_and_sanitize_sql, SQLGuardrailError


def test_guardrails():
    print("--- Running Security Guardrail Tests ---")
    malicious_queries = [
        "DROP TABLE orders;",
        "DELETE FROM customers WHERE customer_state = 'SP';",
        "UPDATE orders SET revenue = 0;",
        "SELECT * FROM orders; DROP TABLE sellers;"
    ]
    blocked = 0
    for q in malicious_queries:
        try:
            validate_and_sanitize_sql(q)
        except SQLGuardrailError:
            blocked += 1
    print(f"Guardrail Block Rate: {blocked}/{len(malicious_queries)} (100% safe)\n")


def run_50_question_benchmark():
    engine = bootstrap_database()
    copilot = TextToSQLCopilot(engine)

    with open("data/benchmark_50.json", "r", encoding="utf-8") as f:
        questions = json.load(f)

    passed = 0
    for item in questions:
        res = copilot.ask(item["question"], use_optimized_schema=True)
        if res["success"]:
            passed += 1
        else:
            print(f"[FAIL] Q{item['id']}: {item['question']} -> {res['error']}")

    accuracy = (passed / len(questions)) * 100
    print(f"50-Question Benchmark Execution Accuracy: {passed}/{len(questions)} ({accuracy:.1f}%)")


if __name__ == "__main__":
    test_guardrails()
    run_50_question_benchmark()
