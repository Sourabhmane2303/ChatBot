"""
Payment-status questions, e.g. "Has Rahul Sharma paid yet?"

Flow: question -> LLM writes a SELECT -> validated + run read-only -> LLM polishes the rows.

Guardrails (the LLM is not trusted):
  * the LLM can only query a view called `txn`, which is the real table already
    filtered to the caller's account_id, so it cannot read other accounts
  * single SELECT only, no comments, no write/DDL keywords, no other tables
  * result wrapped in a hard LIMIT, read-only session, 5 s statement timeout
Best backstop: connect with a Postgres role that has SELECT-only rights.
"""
import json
import logging
import os
import re
from datetime import date, datetime
from decimal import Decimal

import psycopg2
import psycopg2.extras
from langchain_groq import ChatGroq

log = logging.getLogger("payment_service")

# ── Adjust to your real table / column names ──────────────────
TABLE = "transactions"
ACCOUNT_COL = "account_id"
SCHEMA = """txn(
  value_date date,      -- date the payment took effect
  post_date date,
  details text,         -- narration, contains the payer/payee name (UPI/NEFT/IMPS text)
  debit numeric,        -- money going OUT of the account (null/0 if none)
  credit numeric,       -- money coming IN to the account (null/0 if none)
  balance numeric
)"""


class PaymentQueryError(ValueError):
    """The generated SQL was rejected or could not be produced."""


class NoPersonError(PaymentQueryError):
    """No person was named, so this is not a payment-status question."""


# ── 1. Intent detection (strict, so normal RAG questions are untouched) ──
_PAY_WORD = re.compile(
    r"\b(paid|pay|pays|paying|payment|payments|received|settled|cleared|remitted|transferred|dues?|outstanding)\b", re.I)
_STATUS_CUE = re.compile(
    r"\b(has|have|had|did|does|do|is|was|any|yet|last|latest|recent|status|done|made|pending|not)\b", re.I)
# general knowledge questions ("what is the payment policy?") must still go to RAG
_GENERIC = re.compile(
    r"^\s*(what|how|why|explain|define|describe|tell me about|list|which|where)\b.*"
    r"\b(policy|process|procedure|methods?|gateway|terms|rules?|charges|fees|modes?|options?|limits?)\b", re.I)


def is_payment_status_request(question: str) -> bool:
    """Broad on purpose. If no person is named, answer_payment_question raises NoPersonError
    and /ask falls through to RAG, so a false positive costs nothing."""
    if _GENERIC.search(question):
        return False
    return bool(_PAY_WORD.search(question) and _STATUS_CUE.search(question))


# ── 2. LLM helpers ────────────────────────────────────────────
def _llm() -> ChatGroq:
    # Swap for your existing LLM getter if you have one.
    return ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                    temperature=0, api_key=os.getenv("GROQ_API_KEY"))


_SQL_PROMPT = """You write one PostgreSQL SELECT for a bank-statement database.

Table (the ONLY table you may use):
{schema}

Step 1 - identify the counterparty in the question. It can be a person ("Rahul Sharma"),
a company ("Acme Traders Pvt Ltd"), or a narration keyword ("NEFT-SALARY-CORP", "UPI-RAHUL").
The name changes from question to question; take it only from the user's words, never invent
or correct it. Ignore filler words (is, has, payment, done, yet, by, from, the, please).

Step 2 - write the query:
- Query only `txn`. Never mention any other table.
- The name appears inside `details`. Split it on spaces and hyphens and match EVERY word,
  case-insensitively, e.g. details ILIKE '%neft%' AND details ILIKE '%salary%'.
  Skip words shorter than 3 letters, and words like pvt, ltd, limited, private.
- "paid by X", "done by X", "from X", "has X paid" = money received: add credit > 0.
  "paid to X", "did we pay X" = money sent: add debit > 0.
- No date filters. Newest first: ORDER BY value_date DESC, post_date DESC. LIMIT 5.
- Select: value_date, post_date, details, debit, credit, balance.
- One statement, no semicolon, no comments.
- If the question contains no name or keyword at all, set sql to null.

Examples:
Q: Has Rahul Sharma paid yet?
{{"name": "Rahul Sharma", "sql": "SELECT value_date, post_date, details, debit, credit, balance FROM txn WHERE details ILIKE '%rahul%' AND details ILIKE '%sharma%' AND credit > 0 ORDER BY value_date DESC, post_date DESC LIMIT 5"}}
Q: did we pay Acme Traders Pvt Ltd
{{"name": "Acme Traders", "sql": "SELECT value_date, post_date, details, debit, credit, balance FROM txn WHERE details ILIKE '%acme%' AND details ILIKE '%traders%' AND debit > 0 ORDER BY value_date DESC, post_date DESC LIMIT 5"}}

Today is {today}.
Output ONLY JSON: {{"name": "<name or null>", "sql": "<query or null>"}}

Question: {question}"""

_POLISH_PROMPT = """You are a banking assistant. Answer the user's question using ONLY the rows below.

Rules:
- Lead with the answer (yes, a payment was found / no matching payment found).
- Give the LAST payment: amount in INR, date, and how many days ago (days_ago is provided), plus the reference text from details.
- Do not invent or round amounts. Do not guess names or reasons.
- If there are no rows, say no matching transaction was found in the account records; do NOT claim the person definitely has not paid.
- Max 3 sentences, plain text, no markdown.

Today: {today}
Question: {question}
Rows (newest first): {rows}"""


def _generate_sql(question: str) -> tuple[str, str]:
    raw = _llm().invoke(_SQL_PROMPT.format(
        schema=SCHEMA, today=date.today().isoformat(), question=question)).content
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise PaymentQueryError("The model did not return a query.")
    data = json.loads(m.group(0))
    if not data.get("sql"):
        raise NoPersonError("No person named.")
    return data.get("name") or "", data["sql"]


# ── 3. Validation ─────────────────────────────────────────────
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy|call|execute|"
    r"pg_\w+|information_schema|dblink|lo_\w+|set|into)\b", re.I)


def validate_sql(sql: str, question: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    if ";" in sql or "--" in sql or "/*" in sql:
        raise PaymentQueryError("Rejected: multiple statements or comments.")
    if not re.match(r"select\b", sql, re.I):
        raise PaymentQueryError("Rejected: only SELECT is allowed.")
    if _FORBIDDEN.search(sql) or re.search(rf"\b{TABLE}\b", sql, re.I):
        raise PaymentQueryError("Rejected: forbidden keyword or table.")
    # Every quoted literal must be a name the USER typed (no invented names, no quote tricks)
    if sql.count("'") % 2:
        raise PaymentQueryError("Rejected: unbalanced quotes.")
    q = question.lower()
    for lit in re.findall(r"'([^']*)'", sql):
        word = lit.strip("%").strip().lower()
        if not word or not re.fullmatch(r"[\w .&-]+", word) or word not in q:
            raise PaymentQueryError("I couldn't identify the name in your question. Please type it exactly as it appears.")
    if re.search(r"\bfrom\s+txn\s*,", sql, re.I):
        raise PaymentQueryError("Rejected: comma join.")
    tables = re.findall(r'\b(?:from|join)\s+([\w."]+)', sql, re.I)
    if not tables or any(t.lower() != "txn" for t in tables):
        raise PaymentQueryError("Rejected: query must read only `txn`.")
    return f"SELECT * FROM ({sql}) q LIMIT 10"   # hard cap whatever the LLM wrote


# ── 4. Execution (read-only, scoped to the account) ───────────
def _connect():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"), port=os.getenv("DB_PORT", "5000"),
        dbname=os.getenv("DB_NAME", "postgres"), user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"), options="-c statement_timeout=5000")


def _jsonable(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return v


def run_query(safe_sql: str, account_id: str | None) -> list[dict]:
    if account_id:
        base = f"SELECT * FROM {TABLE} WHERE {ACCOUNT_COL} = %(account_id)s"
    else:
        base = f"SELECT * FROM {TABLE}"      # in production, always require account_id
    # '%' inside LLM literals (ILIKE '%x%') must be doubled because we pass params
    full = f"WITH txn AS ({base}) {safe_sql.replace('%', '%%')}"
    conn = _connect()
    try:
        conn.set_session(readonly=True, autocommit=True)
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(full, {"account_id": account_id})
            return [{k: _jsonable(v) for k, v in r.items()} for r in cur.fetchall()]
    finally:
        conn.close()


# ── 5. Polish ─────────────────────────────────────────────────
def _polish(question: str, rows: list[dict]) -> str:
    today = date.today()
    for r in rows:
        try:
            r["days_ago"] = (today - date.fromisoformat(r["value_date"])).days
        except Exception:
            pass
    try:
        return _llm().invoke(_POLISH_PROMPT.format(
            today=today.isoformat(), question=question,
            rows=json.dumps(rows, ensure_ascii=False))).content.strip()
    except Exception as e:                       # deterministic fallback, no LLM needed
        log.warning("polish failed: %s", e)
        if not rows:
            return "No matching payment was found in the account records."
        r = rows[0]
        amt = r.get("credit") or r.get("debit")
        return f"Last matching payment: INR {amt:,.2f} on {r['value_date']} ({r['details']})."


# ── Public entry point ────────────────────────────────────────
def answer_payment_question(question: str, account_id: str | None = None) -> dict:
    name, sql = _generate_sql(question)
    safe_sql = validate_sql(sql, question)
    log.info("payment name=%r SQL: %s", name, safe_sql)
    print("PAYMENT NAME:", name)
    print("PAYMENT SQL:", safe_sql)
    rows = run_query(safe_sql, account_id)
    return {"answer": _polish(question, rows), "rows": rows, "sql": safe_sql, "name": name}