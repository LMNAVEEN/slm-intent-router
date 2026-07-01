"""
Minimal FAISS-backed retrieval store over sample Hexaware internal KB documents.
Lazy-initialized on first retrieve() call (no cost at import time).
Embeddings: sentence-transformers all-MiniLM-L6-v2 (fast, ~80MB download once).
"""
import numpy as np

_DOCS = [
    {
        "title": "VPN Access & Remote Connection Guide",
        "content": (
            "To connect to the Hexaware VPN: install the GlobalProtect client from the IT portal. "
            "Use your employee email and Active Directory password. If your VPN certificate has expired, "
            "submit a ticket to helpdesk@hexaware.com with subject 'VPN Certificate Renewal'. "
            "For MFA issues, contact IT Support at ext. 1234. "
            "VPN sessions auto-expire after 8 hours of inactivity. "
            "For remote desktop access, use Citrix Workspace available at citrix.hexaware.com."
        ),
    },
    {
        "title": "Leave Policy Overview",
        "content": (
            "Hexaware employees are entitled to 21 days of Paid Time Off (PTO) per year, accruing monthly. "
            "In addition, 12 national holidays are observed. Sick leave: 10 days per year, non-carry-over. "
            "Up to 10 unused PTO days can be carried to the next calendar year. "
            "Leave requests must be submitted via the HR portal at least 48 hours in advance. "
            "Emergency leaves can be reported on the same day via your manager's direct message. "
            "Parental leave: 12 weeks paid for primary caregiver, 4 weeks for secondary caregiver."
        ),
    },
    {
        "title": "Health Insurance & Benefits Enrollment",
        "content": (
            "New employees can enroll in health insurance within 30 days of joining. "
            "Plans: Silver (individual), Gold (individual + family), Platinum (comprehensive family). "
            "Dental and vision riders can be added during open enrollment (November 1–15). "
            "For enrollment assistance, contact benefits@hexaware.com. "
            "Premiums are deducted from salary on the 1st of each month. "
            "Claims must be submitted within 90 days of the medical event via the insurer portal."
        ),
    },
    {
        "title": "New Employee Laptop & IT Setup",
        "content": (
            "IT will pre-configure your laptop with standard software before your first day. "
            "First-time login: use employee ID as username, temporary password emailed to personal address. "
            "Change password immediately via Ctrl+Alt+Del > Change Password. "
            "Required software: Microsoft 365, Slack, Jira, GlobalProtect VPN, Zoom. "
            "Software requests: log a ticket on the IT Self-Service portal (itportal.hexaware.com). "
            "Hardware issues: walk-in IT support is available 9am–6pm on floor 3, or email it-support@hexaware.com."
        ),
    },
    {
        "title": "Expense Reimbursement Policy",
        "content": (
            "Business expenses must be submitted within 30 days of incurring the cost. "
            "Eligible expenses: travel (economy class), accommodation (up to $200/night), "
            "meals (up to $50/day), client entertainment (requires manager pre-approval). "
            "Submit via the Concur expense portal with original receipts attached. "
            "Reimbursements are processed within 15 business days. "
            "Expenses above $500 require VP-level approval before submission. "
            "International travel requires pre-trip approval from your business unit head."
        ),
    },
    {
        "title": "Performance Review & Career Development",
        "content": (
            "Hexaware runs biannual performance reviews: mid-year (July) and year-end (December). "
            "Employees self-assess on 5 competency areas, then meet their manager for calibration. "
            "Ratings: Exceeds Expectations, Meets Expectations, Needs Improvement. "
            "Promotions are tied to year-end ratings and band availability, reviewed every Q1. "
            "Training budget: $1,500 per employee per year for external courses and certifications. "
            "Internal learning resources are available on the Hexaware Learning Portal (learn.hexaware.com)."
        ),
    },
    {
        "title": "Work From Home & Hybrid Work Guidelines",
        "content": (
            "Employees in hybrid roles may work from home up to 3 days per week. "
            "WFH days must be agreed with your team lead and logged in the attendance system. "
            "Core collaboration hours: 10am–3pm in your local timezone. "
            "WFH equipment allowance: up to $300 one-time reimbursement via Concur. "
            "All work must be performed on company-issued devices for data security compliance. "
            "Stable broadband internet is required; Hexaware does not reimburse internet bills."
        ),
    },
]

_embed_model = None
_index = None


def _build_index():
    import faiss
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [d["content"] for d in _DOCS]
    embeddings = model.encode(texts, normalize_embeddings=True).astype("float32")

    # Inner product on L2-normalized vectors == cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return model, index


def _ensure_loaded():
    global _embed_model, _index
    if _embed_model is None:
        _embed_model, _index = _build_index()


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Return the top_k most relevant internal KB docs for query."""
    _ensure_loaded()
    q_vec = _embed_model.encode([query], normalize_embeddings=True).astype("float32")
    _, indices = _index.search(q_vec, top_k)
    return [_DOCS[i] for i in indices[0] if 0 <= i < len(_DOCS)]
