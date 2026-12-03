"""One input box for everything. POST /api/chat reads the message (and an optional PDF), decides which feature
should handle it, and returns a typed reply the UI renders as a card. Money only moves in POST /api/confirm.

Reply types: payment, report, history, summary, statement, answer, text, ingested, clarify, error."""
import re

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel

import orgiq_routes
from neft import service as neft
from neft.llm_intent import OD_RE, PAY_RE
from neft.settings import MAX_PDF_BYTES
from services.statement_service import is_statement_request

router = APIRouter(prefix="/api")

# "Has Rahul paid?" and "What is the status of my payment?" are questions, not instructions to pay.
QUESTION_RE = re.compile(r"\?|\b(has|did|does|status|paid|when|why|how|what|which|who)\b", re.I)
INGEST_RE = re.compile(r"\b(ingest|knowledge[\s-]?base|kb|index|add (?:this|it|the (?:file|pdf|document)) to)\b", re.I)
INVOICE_RE = re.compile(r"\b(invoice|bill)\b", re.I)
# "show my last 10 payments", "recent transactions", "payment history", "list payments to Rahul"
HISTORY_RE = re.compile(
    r"\b(last|recent|latest|previous|past)\s+(\d+\s+)?(payments?|transactions?|transfers?)\b"
    r"|\b(payment|transaction|transfer)s?\s+history\b"
    r"|\b(show|list|display|view)\s+(me\s+)?(my\s+|all\s+|the\s+)?(recent\s+)?(payments?|transactions?)\b", re.I)
# "how much did I pay this month", "payment summary", "top suppliers this year"
SUMMARY_RE = re.compile(
    r"\bhow\s+much\b.*\b(pay|paid|spent|spend|spending|expenses?|expenditure)\b"
    r"|\b(total|sum)\b.*\b(paid|payments?|spent|spend|spending|expenses?|expenditure|outflow)\b"
    r"|\b(my|our|monthly|yearly|annual)\s+(total\s+)?(expenses?|expenditure|spending|spend)\b"
    r"|\b(expenses?|expenditure|payments?|spend|spending|supplier|vendor)s?\s+(summary|report|breakdown)\b"
    r"|\b(summary|breakdown)\s+of\s+(my\s+|our\s+)?(payments?|expenses?|spend|spending)\b"
    r"|\b(top|biggest|largest|main)\s+(\d+\s+)?(suppliers?|vendors?|payees?)\b"
    r"|\bwho\b.*\b(pay|paid)\b.*\b(most|more)\b", re.I)
# "pay me", "should I pay" and questions about the organisation's documents ("expense reimbursement policy") are not summaries
NOT_SUMMARY_RE = re.compile(r"\b(pay|paid|pays)\s+me\b|\bowe[sd]?\s+me\b|\b(should|must|need|will|would|can|could)\b"
                            r"|\b(policy|policies|allowed|reimburse\w*|claims?|rules?|guidelines?)\b", re.I)
STATUS_RE = re.compile(r"\b(status|has|have|did|does|paid)\b", re.I)    # these are payment-status questions, not a list


def classify(msg: str, has_file: bool, file_action: str | None = None) -> str:
    """Cheap rules only. Returns: ingest | pay | clarify_file | empty | statement | history | summary | need_invoice | od_report | ask.
    Statement is checked before 'send/transfer' words, and the payment-status question falls through to ask()."""
    if has_file:
        if file_action in ("pay", "ingest"):
            return file_action
        if INGEST_RE.search(msg):
            return "ingest"
        if PAY_RE.search(msg) or INVOICE_RE.search(msg):
            return "pay"
        return "clarify_file"
    if not msg:
        return "empty"
    if is_statement_request(msg):
        return "statement"
    if HISTORY_RE.search(msg) and not STATUS_RE.search(msg):
        return "history"
    if SUMMARY_RE.search(msg) and not NOT_SUMMARY_RE.search(msg) and not OD_RE.search(msg):
        return "summary"
    if PAY_RE.search(msg) and not QUESTION_RE.search(msg):
        return "need_invoice"
    if OD_RE.search(msg) and not PAY_RE.search(msg):
        return "od_report"
    return "ask"


def _text(t: str, **extra) -> dict:
    return {"type": "text", "text": t} | extra


def _error(e: HTTPException) -> dict:
    return {"type": "error", "text": e.detail if isinstance(e.detail, str) else "Something went wrong.", "code": e.status_code}


def _neft(msg: str, data: bytes | None) -> dict:
    try:
        r = neft.prepare(msg, data)
    except HTTPException as e:
        return _error(e)
    return r | {"type": r["kind"]}                      # "payment" form or "report"


def _ask(msg: str, pdf_name: str | None, live_search: bool | None, request: Request) -> dict:
    names = list(orgiq_routes.chunk_store)
    pdf = pdf_name or (names[0] if len(names) == 1 else "default")
    try:
        r = orgiq_routes.run_ask(msg, pdf, live_search, request.app.state.bridge)
    except HTTPException as e:
        if e.status_code != 404:
            return _error(e)
        if not names:
            return _text("No documents are loaded yet. Attach a PDF and choose \"Add to knowledge base\".")
        return {"type": "clarify", "text": "Which document should I use for this question?",
                "choices": [{"label": n, "pdf_name": n} for n in names]}
    if r["status"] == "statement":
        return {"type": "statement", "text": r["answer"], "download_url": r["download_url"], "formats": ["xlsx", "pdf"]}
    if r["status"] in ("payment_status", "payment_rejected"):
        return _text(r["answer"], status=r["status"])
    return {"type": "answer", "text": r["answer"], "sources": r["sources"], "status": r["status"],
            "live_mode": r["live_mode"], "tools_used": r["tools_used"]}


@router.post("/chat")
def chat(request: Request,
         message: str = Form(""),
         file: UploadFile | None = File(None),
         file_action: str | None = Form(None),      # "pay" or "ingest": sent back after a clarify reply
         pdf_name: str | None = Form(None),         # sent back after choosing a document
         live_search: bool | None = Form(None)):
    msg = message.strip()
    has_file = file is not None and bool(file.filename)
    intent = classify(msg, has_file, file_action)

    if intent == "empty":
        return _text("Type a message, or attach an invoice PDF to pay.")
    if intent == "clarify_file":
        return {"type": "clarify", "text": "What should I do with this PDF?",
                "choices": [{"label": "Pay this invoice", "file_action": "pay"},
                            {"label": "Add to knowledge base", "file_action": "ingest"}]}
    if intent == "ingest":
        try:
            r = orgiq_routes.ingest_file(file.filename, file.file)
        except HTTPException as e:
            return _error(e)
        return {"type": "ingested", "text": r["message"], "pdf_name": r["pdf_name"], "total_chunks": r["total_chunks"]}
    if intent == "pay":
        return _neft(msg, file.file.read(MAX_PDF_BYTES + 1))
    if intent == "need_invoice":
        return _text("To pay, attach the invoice PDF. It supplies the beneficiary's bank details, and you will review "
                     "the NEFT form before anything is sent.")
    if intent == "od_report":
        return _neft(msg, None)
    if intent == "history":
        return neft.payment_history(msg) | {"type": "history"}
    if intent == "summary":
        return neft.payments_summary(msg) | {"type": "summary"}
    return _ask(msg, pdf_name, live_search, request)


class ConfirmReq(BaseModel):
    ref_no: str
    od_confirmed: bool = False


@router.post("/confirm")
def confirm(req: ConfirmReq):
    return neft.confirm(req.ref_no, req.od_confirmed)


@router.get("/account")
def account():
    return neft.account_info()


@router.get("/documents")
def documents():
    return orgiq_routes.list_documents()


@router.post("/documents")
def add_document(file: UploadFile = File(...)):
    return orgiq_routes.ingest_file(file.filename or "", file.file)