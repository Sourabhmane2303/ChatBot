# ── SERVICE 5: STATEMENT SERVICE ─────────────────────────────
# Responsibility: Turn "statement of last 3 months" into a date range,
#                 fetch matching rows from PostgreSQL, build an Excel file.
#
# Design: the LLM never writes SQL. It (at most) returns a date range, which is
# validated and passed to a parameterized query. Common phrases are handled by
# deterministic rules first, so most requests need no LLM call at all.

import io
import json
import os
import re
from datetime import date, timedelta

import pandas as pd
from dotenv import load_dotenv
from dateutil.relativedelta import relativedelta
from fastapi import HTTPException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

from config import llm

load_dotenv()  # make sure .env is read before the DB settings below

# DB connection built from separate .env params (URL.create escapes special
# characters in the password for you, so no manual encoding needed)
DB_URL = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER", "postgres"),
    password=os.getenv("DB_PASSWORD", ""),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5000")),
    database=os.getenv("DB_NAME", "postgres"),
)
# Only payments with this status appear in the statement. Run
# SELECT DISTINCT status FROM transactions;  and set the right word in .env if needed.
STATUS_OK = os.getenv("STATEMENT_OK_STATUS", "SUCCESS")
MAX_RANGE_DAYS = int(os.getenv("STATEMENT_MAX_DAYS", "731"))

_engine = create_engine(DB_URL, pool_pre_ping=True)

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def _num(token: str):
    return int(token) if token.isdigit() else _WORDS.get(token)


def _fy(start_year: int):
    return date(start_year, 4, 1), date(start_year + 1, 3, 31)


def rule_based_period(question: str, today: date):
    """Handles the common phrases. Returns (start, end) or None."""
    q = question.lower()
    first = today.replace(day=1)

    # explicit financial year: "FY 2025-26", "financial year 2024-25"
    m = re.search(r"(?:fy|financial year)\s*(\d{4})\s*[-/]\s*(\d{2,4})", q)
    if m:
        return _fy(int(m.group(1)))

    if re.search(r"(last|previous)\s+(financial year|fy)", q):
        return _fy(today.year - 1 if today.month >= 4 else today.year - 2)
    if re.search(r"(this|current)\s+(financial year|fy)", q):
        start, _ = _fy(today.year if today.month >= 4 else today.year - 1)
        return start, today

    # last N months -> N full calendar months, excluding the current month
    m = re.search(r"(?:last|past|previous)\s+(\d+|[a-z]+)\s+months?", q)
    if m and _num(m.group(1)):
        n = _num(m.group(1))
        return first - relativedelta(months=n), first - timedelta(days=1)

    m = re.search(r"(?:last|past|previous)\s+(\d+|[a-z]+)\s+days?", q)
    if m and _num(m.group(1)):
        return today - timedelta(days=_num(m.group(1))), today

    if re.search(r"(last|previous)\s+month", q):
        return first - relativedelta(months=1), first - timedelta(days=1)
    if re.search(r"(this|current)\s+month", q):
        return first, today
    if re.search(r"(last|previous)\s+year", q):
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    if re.search(r"(this|current)\s+year", q):
        return date(today.year, 1, 1), today
    return None


def llm_period(question: str, today: date):
    """Fallback for phrasing the rules don't cover (e.g. 'March to June', 'since Diwali')."""
    prompt = ChatPromptTemplate.from_template("""
    Convert the statement request into a date range. Today is {today}.
    Return ONLY JSON like {{"start_date": "YYYY-MM-DD", "end_date": "YYYY-MM-DD"}}.
    If the request does not clearly specify a period, return {{"error": "clarify"}}.

    Request: {question}
    """)
    chain = prompt | llm | StrOutputParser()
    try:
        raw = chain.invoke({"today": today.isoformat(), "question": question})
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        if "error" in data:
            return None
        return date.fromisoformat(data["start_date"]), date.fromisoformat(data["end_date"])
    except Exception as e:
        print(f"[Service 5] ⚠️  LLM period parse failed: {e}")
        return None


_NOT_STATEMENT = re.compile(
    r"\b(vision|mission|policy|privacy|income|financial|press|purpose|position|problem|value)s?\s+statements?\b", re.I)


def is_statement_request(question: str) -> bool:
    """True only when the message is asking for the user's own account statement.
    Questions about documents ("vision statement", "what is a bank statement?")
    must still go to the RAG agent."""
    if _NOT_STATEMENT.search(question):
        return False
    if not re.search(r"\bstatement\b|\bpassbook\b|\btransaction\s+history\b", question, re.I):
        return False
    has_period = rule_based_period(question, date.today()) is not None
    has_action = re.search(r"\b(give|show|send|get|download|need|want|generate|fetch|export)\b", question, re.I)
    return bool(has_period or has_action)


def validate_range(start: date, end: date, today: date = None) -> tuple[date, date]:
    today = today or date.today()
    if start > end:
        raise HTTPException(status_code=422, detail="Start date is after end date.")
    if end > today:
        end = today
    if (end - start).days > MAX_RANGE_DAYS:
        raise HTTPException(status_code=422, detail=f"Range too long (max {MAX_RANGE_DAYS} days).")
    return start, end


def resolve_period(question: str, today: date = None) -> tuple[date, date]:
    today = today or date.today()
    period = rule_based_period(question, today) or llm_period(question, today)

    if not period:
        raise HTTPException(status_code=422,
                            detail="Which period do you need? e.g. 'last month', 'last 3 months', 'FY 2025-26'.")
    start, end = validate_range(*period, today=today)
    print(f"[Service 5] ✅ Period resolved → {start} to {end}")
    return start, end


def fetch_statement(start: date, end: date, account_id: str = None) -> pd.DataFrame:
    if not account_id:
        raise HTTPException(status_code=400, detail="account_id is required")

    # end + 1 day, because created_at is a timestamp (BETWEEN would miss the last day)
    params = {"start": start, "end_excl": end + timedelta(days=1),
              "acct": str(account_id), "ok_status": STATUS_OK}

    # bank_balance holds only the CURRENT balance, so the balance after each payment is
    # worked backwards: current balance - net effect (credits - debits) of all LATER payments.
    # The date filter is applied at the very end, so older/newer payments still count.
    sql = text("""
        WITH tx AS (
            SELECT txn_id, created_at, beneficiary_name,
                   CASE WHEN sender_account_no::text = :acct THEN amount ELSE 0 END AS debit,
                   CASE WHEN beneficiary_account_no::text = :acct THEN amount ELSE 0 END AS credit
            FROM transactions
            WHERE (sender_account_no::text = :acct OR beneficiary_account_no::text = :acct)
              AND UPPER(status) = UPPER(:ok_status)
        ),
        run AS (
            SELECT tx.*,
                   (SELECT balance FROM bank_balance WHERE account_no::text = :acct LIMIT 1)
                   - COALESCE(SUM(credit - debit) OVER (
                         ORDER BY created_at DESC, txn_id DESC
                         ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS bal
            FROM tx
        )
        SELECT created_at::date AS "Value Date",
               created_at::date AS "Post Date",
               beneficiary_name AS "Details",
               debit  AS "Debit",
               credit AS "Credit",
               bal    AS "Balance"
        FROM run
        WHERE created_at >= :start AND created_at < :end_excl
        ORDER BY created_at, txn_id
    """)
    try:
        with _engine.connect() as conn:
            df = pd.read_sql(sql, conn, params=params)
    except SQLAlchemyError as e:
        print(f"[Service 5] ❌ Database error ({DB_URL.host}:{DB_URL.port}/{DB_URL.database} "
              f"as {DB_URL.username}): {e}")
        raise HTTPException(status_code=503, detail="Could not read from the database. Check the server console.")

    print(f"[Service 5]  Fetched {len(df)} transactions")
    return df


def fetch_holder(account_id: str) -> dict:
    """Name / account no / IFSC shown under the PDF title.
    Name comes from bank_balance. IFSC comes from the latest payment where this account was
    the beneficiary; if there is none, STATEMENT_IFSC from .env (your bank's IFSC) is used."""
    holder = {"name": "", "account_no": str(account_id), "ifsc": os.getenv("STATEMENT_IFSC", "")}
    try:
        with _engine.connect() as conn:
            row = conn.execute(
                text("SELECT beneficiary_name FROM bank_balance WHERE account_no::text = :acct LIMIT 1"),
                {"acct": str(account_id)}).first()
            if row and row[0]:
                holder["name"] = row[0]
            row = conn.execute(
                text("""SELECT beneficiary_ifsc FROM transactions
                        WHERE beneficiary_account_no::text = :acct AND beneficiary_ifsc IS NOT NULL
                        ORDER BY created_at DESC LIMIT 1"""),
                {"acct": str(account_id)}).first()
            if row and row[0]:
                holder["ifsc"] = row[0]
    except SQLAlchemyError as e:
        print(f"[Service 5] ⚠️  Holder lookup failed: {e}")
    return holder


def build_excel(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl", datetime_format="DD-MM-YYYY", date_format="DD-MM-YYYY") as xw:
        df.to_excel(xw, sheet_name="Statement", index=False)
        ws = xw.sheets["Statement"]
        ws.freeze_panes = "A2"
        for col, width in zip("ABCDEF", (14, 14, 48, 14, 14, 16)):
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=2, min_col=4, max_col=6):
            for cell in row:
                cell.number_format = "#,##0.00"
    return buf.getvalue()


def build_pdf(df: pd.DataFrame, start: date, end: date, holder: dict) -> bytes:
    """Same 6 columns as the Excel. holder = {"name", "account_no", "ifsc"} is shown
    under the title, not inside the table."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm, title="Account Statement")
    cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=8, leading=10)
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15, leading=19)
    info = ParagraphStyle("info", fontName="Helvetica", fontSize=9.5, leading=14)

    def money(v):
        return "" if pd.isna(v) or float(v) == 0 else f"{float(v):,.2f}"

    def bal(v):
        return "" if pd.isna(v) else f"{float(v):,.2f}"

    def day(v):
        return pd.to_datetime(v).strftime("%d-%m-%Y")

    def esc(v):  # keep names like "A & B" from breaking the PDF markup
        return str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    rows = [[Paragraph(h, head) for h in ("Value Date", "Post Date", "Details", "Debit", "Credit", "Balance")]]
    for _, r in df.iterrows():
        rows.append([Paragraph(day(r["Value Date"]), cell), Paragraph(day(r["Post Date"]), cell),
                     Paragraph(esc(r["Details"] or ""), cell),
                     Paragraph(money(r["Debit"]), cell), Paragraph(money(r["Credit"]), cell),
                     Paragraph(bal(r["Balance"]), cell)])

    table = Table(rows, colWidths=[22 * mm, 22 * mm, 66 * mm, 24 * mm, 24 * mm, 26 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3864")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (3, 0), (-1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FB")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))

    story = [Paragraph("Account Statement", title),
             Spacer(1, 4),
             Paragraph(f"<b>Beneficiary Name:</b> {esc(holder.get('name') or '-')}", info),
             Paragraph(f"<b>Account No:</b> {esc(holder.get('account_no') or '-')}", info),
             Paragraph(f"<b>IFSC Code:</b> {esc(holder.get('ifsc') or '-')}", info),
             Paragraph(f"<b>Period:</b> {start:%d %b %Y} to {end:%d %b %Y}", info),
             Spacer(1, 10), table]
    doc.build(story)
    return buf.getvalue()