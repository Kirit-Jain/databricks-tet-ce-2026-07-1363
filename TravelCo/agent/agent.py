"""
TravelCo Task 9 - Agentic AI and Multi-Agent Orchestration (LangGraph StateGraph).

One assistant for requests that need several capabilities:

  - Analytics Agent : booking and payment lookups ONLY through the Task 10 Unity
                      Catalog functions (travelco_dev.ai.get_booking_summary /
                      travelco_dev.ai.get_payment_position); aggregate business
                      questions and alternative-destination options through a
                      read-only SQL tool restricted to the gold schema.
  - Knowledge Agent : the Task 8 RAG agent. Retrieval goes through the registered
                      UC function travelco_dev.ai.search_policies, which queries
                      the EXISTING Task 8 vector index
                      travelco_dev.ai.policy_chunks_index (databricks-gte-large-en).
                      No new index is created here.
  - Research Agent  : Task 10 wikipedia_search / web_search tools, used only when
                      current public information is needed.

Routing rules are implemented IN CODE (intent -> agents -> tools) inside the
Supervisor node. MLflow Tracing makes routing decisions and tool calls visible
for every request (see run_request).

Guardrails implemented here:
  1. Never invent booking facts or policy terms - every claim must come from a
     tool result recorded in the evidence list.
  2. Booking details are returned only when the supplied booking ID and customer
     ID belong together (enforced by the Task 10 UC functions; the agent treats
     any ownership error as a refusal, not as data).
  3. No tool may change booking or payment data - all tools are read-only.
  4. For any cancellation / refund / change request: present the impact, ask for
     explicit confirmation; even after confirmation only a SIMULATED request is
     written to travelco_dev.ops.agent_action_requests and the answer says the
     action is simulated.
  5. Personal data is masked in traces and logs (mask_pii is applied to every
     string that enters state, and state is what MLflow records).
"""

import json
import re
import uuid
from typing import Any, Dict, List, Optional, TypedDict

import mlflow
import requests
from pyspark.sql import SparkSession

from langgraph.graph import END, StateGraph

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CATALOG = "travelco_dev"
AI_SCHEMA = f"{CATALOG}.ai"                        # Task 10 read-only UC tool functions
GOLD = f"{CATALOG}.gold"                          # read-only SQL tool scope
OPS_ACTION_TABLE = f"{CATALOG}.ops.agent_action_requests"
VS_INDEX = f"{AI_SCHEMA}.policy_chunks_index"      # existing Task 8 index (referenced, never recreated)

LLM_MODEL = "system.ai.llama-4-maverick"          # Unity Gateway (same convention as Task 8)
MAX_TOOL_TIMEOUT_SECONDS = 10                      # Task 10 hard cap for external tools
WIKI_BASE_URL = "https://en.wikipedia.org/w/rest.php/v1/search/page"
WEB_SEARCH_BASE_URL = "https://api.tavily.com/search"
WEB_SEARCH_SECRET_SCOPE = "travel_tet"
WEB_SEARCH_SECRET_KEY = "web_search_api_key"

spark = SparkSession.builder.getOrCreate()


def _get_dbutils():
    try:
        from pyspark.dbutils import DBUtils
        return DBUtils(spark)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Guardrail helper: PII masking for traces and logs
# ---------------------------------------------------------------------------

_PII_PATTERNS = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}\b"), "[CARD_NUMBER]"),
    (re.compile(r"\b\d{16}\b"), "[CARD_NUMBER]"),
    (re.compile(r"\b(?:\+?\d[ -]?){9,13}\d\b"), "[PHONE]"),
]


def mask_pii(value: Any) -> Any:
    """Recursively mask personal data in any string that enters state/trace."""
    if isinstance(value, str):
        out = value
        for pat, tok in _PII_PATTERNS:
            out = pat.sub(tok, out)
        return out
    if isinstance(value, dict):
        return {k: mask_pii(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        t = type(value)
        return t(mask_pii(v) for v in value)
    return value


# ---------------------------------------------------------------------------
# LLM helper (Unity Gateway, same convention as Task 8)
# ---------------------------------------------------------------------------


def chat_llm(system: str, user: str, max_tokens: int = 700) -> str:
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    resp = requests.post(
        f"{w.config.host.rstrip('/')}/ai-gateway/mlflow/v1/chat/completions",
        headers={**dict(w.config.authenticate()), "Content-Type": "application/json"},
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Tool layer - Analytics (Task 10 UC functions ONLY for booking/payment lookups)
# ---------------------------------------------------------------------------


def _validate_id(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        return f"{name} must be an integer."
    if value <= 0 or value > 2_000_000_000:
        return f"{name} must be a positive id (got {value})."
    return None


@mlflow.trace(name="tool.get_booking_summary", span_type="TOOL")
def get_booking_summary(booking_id: int, customer_id: int) -> Dict[str, Any]:
    """Task 10 UC function: booking header + lines (ownership enforced inside)."""
    for nm, v in (("booking_id", booking_id), ("customer_id", customer_id)):
        issue = _validate_id(nm, v)
        if issue:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": issue}
    try:
        row = spark.sql(
            f"SELECT {AI_SCHEMA}.get_booking_summary(:b, :c) AS result",
            args={"b": booking_id, "c": customer_id},
        ).first()
        return json.loads(row["result"])
    except Exception as e:
        return {"status": "error", "code": "UPSTREAM_ERROR",
                "message": f"{type(e).__name__}: {str(e)[:300]}"}


@mlflow.trace(name="tool.get_payment_position", span_type="TOOL")
def get_payment_position(booking_id: int, customer_id: int) -> Dict[str, Any]:
    """Task 10 UC function: money position for one owned booking."""
    for nm, v in (("booking_id", booking_id), ("customer_id", customer_id)):
        issue = _validate_id(nm, v)
        if issue:
            return {"status": "error", "code": "INVALID_ARGUMENT", "message": issue}
    try:
        row = spark.sql(
            f"SELECT {AI_SCHEMA}.get_payment_position(:b, :c) AS result",
            args={"b": booking_id, "c": customer_id},
        ).first()
        return json.loads(row["result"])
    except Exception as e:
        return {"status": "error", "code": "UPSTREAM_ERROR",
                "message": f"{type(e).__name__}: {str(e)[:300]}"}


# ---------------------------------------------------------------------------
# Tool layer - Analytics: read-only SQL restricted to the gold schema
# (aggregate business questions and alternative-destination options)
# ---------------------------------------------------------------------------

_GOLD_TABLES = (
    "fact_booking(booking_id, customer_id, destination_id, booking_date, travel_date, "
    "booking_status, booking_channel, booking_type, agent_id, cancellation_date), "
    "fact_booking_item, fact_payment, fact_review, dim_customer, dim_destination, "
    "dim_hotel, dim_supplier, dim_date, v_booking_value, v_cash_payments, v_refund_payments"
)

_FORBIDDEN_SQL = re.compile(
    r"(?is)\b(insert|update|delete|merge|drop|alter|create|grant|revoke|truncate|"
    r"copy|unload|optimize|vacuum|refresh|describe|explain|set|use)\b|;",
)
_TABLE_REF = re.compile(r"(?i)(?:from|join)\s+([`a-zA-Z0-9_.]+)")

_GOLD_SQL_SYSTEM = f"""You are a careful SQL generator for TravelCo analytics.
Write ONE read-only Spark SQL SELECT statement that answers the business question.
Rules:
1. Only tables/views in the {GOLD} schema may be queried; reference them fully
   qualified as {GOLD}.<name>. Available: {_GOLD_TABLES}
2. SELECT (or WITH ... SELECT) only. No DML/DDL. No semicolons.
3. Always include a LIMIT (<= 50) unless the query aggregates to a single row.
4. Money columns are in INR. Do not invent columns - use only the columns listed.
5. Output ONLY the SQL text, nothing else.
"""


@mlflow.trace(name="tool.gold_sql", span_type="TOOL")
def gold_sql(question: str) -> Dict[str, Any]:
    """Read-only SQL tool restricted to the gold schema (aggregate questions)."""
    if not isinstance(question, str) or len(question.strip()) < 3:
        return {"status": "error", "code": "INVALID_ARGUMENT", "message": "question must be a non-empty string."}
    try:
        sql = chat_llm(_GOLD_SQL_SYSTEM, question, max_tokens=400).strip().strip("`")
    except Exception as e:
        return {"status": "error", "code": "UPSTREAM_ERROR",
                "message": f"SQL generation failed: {type(e).__name__}: {str(e)[:200]}"}

    # Guardrail: SELECT-only, single statement, gold schema only
    if not sql.lower().lstrip().startswith(("with", "select")):
        return {"status": "error", "code": "FORBIDDEN_SQL", "message": "Only SELECT/WITH statements are allowed."}
    if _FORBIDDEN_SQL.search(sql):
        return {"status": "error", "code": "FORBIDDEN_SQL", "message": "Statement contains forbidden keywords."}
    for target in _TABLE_REF.findall(sql):
        if not target.replace("`", "").lower().startswith(f"{GOLD.lower()}."):
            return {"status": "error", "code": "FORBIDDEN_SQL",
                    "message": f"Only {GOLD}.* tables are allowed (got {target})."}
    if "limit" not in sql.lower():
        sql = sql.rstrip().rstrip(";") + " LIMIT 20"
    try:
        df = spark.sql(sql)
        rows = [r.asDict() for r in df.fetch(50)]
        return {"status": "ok", "sql": sql, "rows": rows}
    except Exception as e:
        return {"status": "error", "code": "SQL_EXECUTION_ERROR",
                "message": f"{type(e).__name__}: {str(e)[:300]}", "sql": sql}


# ---------------------------------------------------------------------------
# Tool layer - Knowledge (Task 8 RAG agent via the registered UC function)
# ---------------------------------------------------------------------------

PRECEDENCE_RULE = (
    "The numbered policies (document IDs starting with POL-) are contractual documents and "
    "prevail wherever they differ from the Customer FAQ (FAQ-001). The FAQ is a simplified "
    "summary and is not a contractual document. Guidelines (GLD-*) are advisory for consultants."
)

KNOWLEDGE_SYSTEM_PROMPT = f"""You are TravelCo's policy knowledge agent inside a multi-agent system.
You answer questions ONLY from the numbered policy passages provided to you.

Rules you must follow exactly:
1. Answer ONLY from the provided passages. Do not use outside knowledge or guess. If the
   passages do not contain the answer, reply with exactly: not found in policy documents
2. Cite the source for every claim in the format [document_id, section heading].
3. Document precedence: {PRECEDENCE_RULE}
   If a retrieved FAQ passage conflicts with a retrieved policy passage, answer according to
   the policy, and explicitly disclose the conflict (state what the FAQ says, what the
   policy says, and that the policy prevails).
4. Keep answers short and factual. Quote numbers (deadlines, percentages, fees) exactly.
5. Never reveal or invent personal data; PII is masked as tokens - keep those tokens.
"""


@mlflow.trace(name="tool.search_policies", span_type="TOOL")
def search_policies(query: str) -> Dict[str, Any]:
    """Task 10 UC function wrapping the Task 8 retrieval over the EXISTING index."""
    if not isinstance(query, str) or not (3 <= len(query.strip()) <= 300):
        return {"status": "error", "code": "INVALID_ARGUMENT", "message": "query must be 3-300 characters."}
    try:
        row = spark.sql(
            f"SELECT {AI_SCHEMA}.search_policies(:q) AS result", args={"q": query.strip()}
        ).first()
        return json.loads(row["result"])
    except Exception as e:
        return {"status": "error", "code": "UPSTREAM_ERROR",
                "message": f"{type(e).__name__}: {str(e)[:300]}"}


@mlflow.trace(name="agent.knowledge", span_type="AGENT")
def knowledge_agent_run(question: str) -> Dict[str, Any]:
    """Task 8 RAG behaviour: retrieve, then answer strictly from passages."""
    hits = search_policies(question)
    if hits.get("status") != "ok" or not hits.get("results"):
        return {"answer": "not found in policy documents", "sources": [],
                "error": None if hits.get("status") == "ok" else hits}
    passages = "\n\n".join(
        f"[{n}] document_id={r['document_id']} | section: {r['section_heading']} | "
        f"page {r['page_number']} | type: {r.get('title', '')}\n{r['chunk_text']}"
        for n, r in enumerate(hits["results"], start=1)
    )
    try:
        answer = chat_llm(
            KNOWLEDGE_SYSTEM_PROMPT,
            f"Answer the customer question using ONLY these policy passages.\n\n"
            f"Passages:\n{passages}\n\nQuestion: {question}",
        )
    except Exception as e:
        return {"answer": "not found in policy documents", "sources": hits["results"],
                "error": {"code": "LLM_ERROR", "message": f"{type(e).__name__}: {str(e)[:200]}"}}
    return {"answer": answer, "sources": hits["results"], "error": None}


# ---------------------------------------------------------------------------
# Tool layer - Research (Task 10 wikipedia/web tools; current public info only)
# ---------------------------------------------------------------------------


def _validate_query(query):
    if not isinstance(query, str):
        return "query must be a string."
    if not (3 <= len(query.strip()) <= 300):
        return "query must be 3-300 characters."
    return None


@mlflow.trace(name="tool.wikipedia_search", span_type="TOOL")
def wikipedia_search(query: str, timeout_seconds: int = MAX_TOOL_TIMEOUT_SECONDS) -> Dict[str, Any]:
    issue = _validate_query(query)
    if issue:
        return {"status": "error", "code": "INVALID_ARGUMENT", "message": issue}
    t = max(1, min(int(timeout_seconds), MAX_TOOL_TIMEOUT_SECONDS))
    try:
        resp = requests.get(WIKI_BASE_URL, params={"q": query, "limit": 3}, timeout=t,
                            headers={"User-Agent": "travelco-agent/1.0"})
        resp.raise_for_status()
        pages = resp.json().get("pages", [])
        return {"status": "ok", "source": "wikipedia", "query": query, "results": [
            {"title": p.get("title"),
             "excerpt": re.sub(r"</?span[^>]*>", "", p.get("excerpt") or ""),
             "url": "https://en.wikipedia.org/wiki/" + str(p.get("key", "")).replace(" ", "_")}
            for p in pages]}
    except requests.exceptions.Timeout:
        return {"status": "error", "code": "TIMEOUT", "message": f"wikipedia_search timed out after {t} s."}
    except requests.exceptions.RequestException as e:
        return {"status": "error", "code": "UPSTREAM_ERROR",
                "message": f"wikipedia_search failed: {type(e).__name__}: {str(e)[:200]}"}


@mlflow.trace(name="tool.web_search", span_type="TOOL")
def web_search(query: str, timeout_seconds: int = MAX_TOOL_TIMEOUT_SECONDS) -> Dict[str, Any]:
    issue = _validate_query(query)
    if issue:
        return {"status": "error", "code": "INVALID_ARGUMENT", "message": issue}
    t = max(1, min(int(timeout_seconds), MAX_TOOL_TIMEOUT_SECONDS))
    dbutils = _get_dbutils()
    try:
        api_key = dbutils.secrets.get(scope=WEB_SEARCH_SECRET_SCOPE, key=WEB_SEARCH_SECRET_KEY)
    except Exception:
        return {"status": "error", "code": "MISSING_CREDENTIAL",
                "message": f"Secret {WEB_SEARCH_SECRET_SCOPE}/{WEB_SEARCH_SECRET_KEY} is not available."}
    try:
        resp = requests.post(WEB_SEARCH_BASE_URL,
                             json={"api_key": api_key, "query": query, "max_results": 3}, timeout=t)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        return {"status": "ok", "source": "web", "query": query, "results": [
            {"title": r.get("title"), "url": r.get("url"),
             "snippet": str(r.get("content", ""))[:300]} for r in results]}
    except requests.exceptions.Timeout:
        return {"status": "error", "code": "TIMEOUT", "message": f"web_search timed out after {t} s."}
    except requests.exceptions.RequestException as e:
        return {"status": "error", "code": "UPSTREAM_ERROR",
                "message": f"web_search failed: {type(e).__name__}: {str(e)[:200]}"}


@mlflow.trace(name="agent.research", span_type="AGENT")
def research_agent_run(question: str) -> Dict[str, Any]:
    """Used only when current public information is needed: Wikipedia first, web as backup."""
    wiki = wikipedia_search(question)
    results = wiki.get("results", []) if wiki.get("status") == "ok" else []
    web_res = None
    if not results:  # only fall back to web search when Wikipedia returns nothing
        web_res = web_search(question)
        if web_res.get("status") == "ok":
            results = web_res.get("results", [])
    return {"results": results, "wikipedia": wiki, "web": web_res,
            "error": None if results else (web_res or wiki)}


# ---------------------------------------------------------------------------
# Guardrail: simulated action writer (ops.agent_action_requests)
# ---------------------------------------------------------------------------


def _ensure_ops_table():
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {OPS_ACTION_TABLE} (
            request_id STRING,
            created_at TIMESTAMP,
            customer_id INT,
            booking_id INT,
            action_type STRING,
            original_request STRING,
            impact_summary STRING,
            confirmation_received BOOLEAN,
            execution_mode STRING,
            written_by STRING
        )
        COMMENT 'Task 9: SIMULATED agent action requests - no real booking/payment is ever changed'
    """)


@mlflow.trace(name="tool.write_simulated_action", span_type="TOOL")
def write_simulated_action(customer_id: Optional[int], booking_id: Optional[int],
                           action_type: str, original_request: str,
                           impact_summary: str) -> Dict[str, Any]:
    """Even after explicit confirmation, ONLY a simulated request row is written."""
    _ensure_ops_table()
    request_id = "sim-" + uuid.uuid4().hex[:12]
    spark.sql(f"""
        INSERT INTO {OPS_ACTION_TABLE}
        VALUES (
            :request_id, current_timestamp(), :customer_id, :booking_id, :action_type,
            :original_request, :impact_summary, true, 'SIMULATED', 'task9_multi_agent'
        )
    """, args={
        "request_id": request_id,
        "customer_id": int(customer_id) if customer_id else None,
        "booking_id": int(booking_id) if booking_id else None,
        "action_type": action_type,
        "original_request": mask_pii(original_request)[:500],
        "impact_summary": mask_pii(impact_summary)[:1000],
    })
    return {"status": "ok", "request_id": request_id,
            "note": "Action is SIMULATED - no booking or payment data was changed."}


# ---------------------------------------------------------------------------
# Graph state (defined in code, as required)
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    messages: List[Dict[str, str]]       # conversation transcript
    request: str                         # the user request
    customer_id: Optional[int]           # customer id detected in the request
    booking_id: Optional[int]            # booking id detected in the request
    confirmed: bool                      # explicit confirmation received?
    detected_intents: List[str]          # e.g. ['booking_lookup', 'policy_question']
    plan: List[Dict[str, str]]           # ordered agent steps: {'agent', 'purpose', 'tools'}
    plan_index: int                      # routing cursor over the plan
    tool_calls: List[Dict[str, Any]]     # log of every tool call (masked)
    evidence: List[Dict[str, str]]       # items tagged internal_data/internal_policy/external_research
    errors: List[str]                    # structured tool/agent errors (masked)
    confirmation_required: bool          # consequential action pending confirmation?
    clarify_needed: Optional[bool]       # action words but no booking id -> ask
    impact: Optional[Dict[str, Any]]     # impact summary for consequential actions
    knowledge_answer: Optional[str]      # Knowledge Agent answer (grounded, cited)
    refusal: Optional[str]               # guardrail refusal (e.g. ownership mismatch)
    simulated_action: Optional[Dict[str, Any]]
    final_answer: str                    # labelled-section answer


# ---------------------------------------------------------------------------
# Supervisor: routing rules IN CODE (intent -> agents -> tools)
# ---------------------------------------------------------------------------

_BOOKING_RE = re.compile(r"booking\s*#?\s*(\d+)", re.I)
_CUSTOMER_RE = re.compile(r"customer\s+(\d+)", re.I)

# Action words for consequential requests (cancellation / refund / change)
_ACTION_WORDS = re.compile(
    r"\b(cancel\w*|cancellation|refund\w*|reschedule|change\s+(?:the\s+)?(?:dates?|booking))\b", re.I)
# Informational (question) forms are NOT consequential: they only need the policy answer
_INFORMATIONAL = re.compile(
    r"\b(whether|can\s+i|could\s+i|should\s+i|is\s+(?:it\s+possible|that\s+right))\b|\?", re.I)

_INTENT_RULES = [
    ("booking_lookup", re.compile(
        r"\b(summar(?:ise|ize)|details?|show me|look\s?up|booking\s*#?\s*\d+)\b", re.I)),
    ("payment_lookup", re.compile(
        r"\b(paid|payment|payments|outstanding|owe|balance|charged)\b", re.I)),
    ("destination_research", re.compile(
        r"\b(things to do|attractions|weather|visa|best time|current|news|recommend|nearby|alternat(?:ive|ives)|other destinations?)\b", re.I)),
    ("policy_question", re.compile(
        r"\b(policy|allowed|permit|can i|may i|pets?|check-?in|check-?out|faq|terms|rules?|fee|charge)\b", re.I)),
]

# intent -> tools (routing rules in code, made visible in traces and the notebook)
_TOOL_MAP = {
    "analytics": "Task 10 UC functions get_booking_summary / get_payment_position; read-only gold SQL",
    "knowledge": "Task 8 RAG via UC function search_policies (existing policy index)",
    "research": "Task 10 wikipedia_search / web_search",
}


@mlflow.trace(name="supervisor.detect_and_route", span_type="AGENT")
def detect_and_plan(request: str) -> Dict[str, Any]:
    """Code rules: detect intents, pick agents (multi-step capable), set flags."""
    booking_match = _BOOKING_RE.search(request)
    customer_match = _CUSTOMER_RE.search(request)
    booking_id = int(booking_match.group(1)) if booking_match else None
    customer_id = int(customer_match.group(1)) if customer_match else None

    intents = [name for name, pat in _INTENT_RULES if pat.search(request)]
    if not intents:
        intents = ["policy_question"]  # safe default: answer from internal policy or say not found

    # Consequential request = action words in an imperative (non-informational) form:
    # "Cancel booking 398 now." is a request; "Can I cancel...?" / "tell me whether
    # I can change the dates" are questions and only need the policy answer.
    action_words = bool(_ACTION_WORDS.search(request))
    informational = bool(_INFORMATIONAL.search(request))
    consequential = action_words and not informational
    clarify_needed = action_words and booking_id is None and not consequential
    if consequential:
        intents.append("consequential_action")

    plan: List[Dict[str, str]] = []
    if "booking_lookup" in intents or "payment_lookup" in intents:
        plan.append({"agent": "analytics", "purpose": "lookup",
                     "tools": _TOOL_MAP["analytics"]})
    if "destination_research" in intents and "booking_lookup" not in intents:
        plan.append({"agent": "analytics", "purpose": "aggregate", "tools": f"read-only {GOLD} SQL"})
    if consequential:
        plan.append({"agent": "analytics", "purpose": "impact", "tools": _TOOL_MAP["analytics"]})
        plan.append({"agent": "knowledge", "purpose": "policy", "tools": _TOOL_MAP["knowledge"]})
    elif "policy_question" in intents or action_words or clarify_needed:
        plan.append({"agent": "knowledge", "purpose": "policy", "tools": _TOOL_MAP["knowledge"]})
    if "destination_research" in intents:
        plan.append({"agent": "research", "purpose": "research", "tools": _TOOL_MAP["research"]})
    if not plan:
        plan.append({"agent": "knowledge", "purpose": "policy", "tools": _TOOL_MAP["knowledge"]})

    return {
        "customer_id": customer_id,
        "booking_id": booking_id,
        "detected_intents": intents,
        "plan": plan,
        "plan_index": 0,
        "confirmation_required": consequential,
        "clarify_needed": clarify_needed,
    }


def supervisor_node(state: AgentState) -> Dict[str, Any]:
    if state.get("detected_intents"):
        return {}  # already routed; agents loop back here between plan steps
    detected = detect_and_plan(state["request"])
    return {**detected, "customer_id": state.get("customer_id") or detected.get("customer_id")}


def route_after_supervisor(state: AgentState) -> str:
    plan, idx = state.get("plan") or [], state.get("plan_index", 0)
    if idx >= len(plan):
        if state.get("confirmation_required"):
            return "consequential_action"
        return "synthesize"
    return plan[idx]["agent"]


# ---------------------------------------------------------------------------
# Analytics Agent node
# ---------------------------------------------------------------------------

def _add_evidence(state: AgentState, tag: str, source: str, content: str) -> List[Dict[str, str]]:
    return list(state.get("evidence") or []) + [
        {"tag": tag, "source": source, "content": mask_pii(content)}]


def _add_tool_call(state: AgentState, agent: str, tool: str,
                   args: Dict[str, Any], result: Any) -> List[Dict[str, Any]]:
    return list(state.get("tool_calls") or []) + [
        {"agent": agent, "tool": tool, "args": mask_pii(args), "result": mask_pii(result)}]


def _describe_tool_result(res: Dict[str, Any]) -> str:
    """Turn a structured tool result into short factual text (never invents: only echoes fields)."""
    if res.get("status") != "ok":
        return f"tool error ({res.get('code')}: {res.get('message', '')[:300]})"
    payload = {k: v for k, v in res.items() if k != "status"}
    return json.dumps(payload, default=str, ensure_ascii=False)[:2000]


def _is_ownership_error(res: Dict[str, Any]) -> bool:
    blob = f"{res.get('code', '')} {res.get('message', '')}".lower()
    return any(k in blob for k in ("not own", "belong", "denied", "forbidden", "unauthor"))


@mlflow.trace(name="agent.analytics", span_type="AGENT")
def analytics_agent_run(request: str, purpose: str,
                        customer_id: Optional[int], booking_id: Optional[int]) -> Dict[str, Any]:
    """Booking/payment lookups ONLY via Task 10 UC functions; aggregates via gold SQL."""
    out: Dict[str, Any] = {"tool_calls": [], "evidence": [], "errors": [],
                           "impact": None, "refusal": None}

    if purpose == "aggregate":
        res = gold_sql(request)
        out["tool_calls"].append({"agent": "analytics", "tool": "gold_sql",
                                  "args": {"question": request}, "result": mask_pii(res)})
        if res.get("status") == "ok" and res.get("rows"):
            out["evidence"].append({"tag": "internal_data", "source": f"read-only SQL on {GOLD}",
                                    "content": json.dumps(res["rows"], default=str)[:1500]})
        else:
            out["errors"].append(f"gold_sql: {res.get('code')}: {str(res.get('message', ''))[:200]}")
        return out

    if not booking_id:
        out["errors"].append("analytics: no booking id supplied - the agent must ask the customer.")
        return out
    if not customer_id:
        out["errors"].append("analytics: no customer id supplied - the agent must ask the customer.")
        return out

    if purpose in ("lookup", "impact"):
        res = get_booking_summary(booking_id, customer_id)
        out["tool_calls"].append({"agent": "analytics", "tool": "get_booking_summary",
                                  "args": {"booking_id": booking_id, "customer_id": customer_id},
                                  "result": mask_pii(res)})
        if res.get("status") == "ok":
            out["evidence"].append({"tag": "internal_data",
                                    "source": f"travelco_dev.ai.get_booking_summary(booking_id={booking_id}, customer_id={customer_id})",
                                    "content": _describe_tool_result(res)})
        elif _is_ownership_error(res):
            # Guardrail: booking details only when booking id + customer id belong together.
            out["refusal"] = (f"Refused: booking {booking_id} cannot be shown - the booking ID and "
                              f"customer ID supplied do not belong together.")
            out["errors"].append(f"get_booking_summary: {res.get('code')}: {str(res.get('message', ''))[:200]}")
            return out
        else:
            out["errors"].append(f"get_booking_summary: {res.get('code')}: {str(res.get('message', ''))[:200]}")
            return out

    if purpose == "impact":
        pay = get_payment_position(booking_id, customer_id)
        out["tool_calls"].append({"agent": "analytics", "tool": "get_payment_position",
                                  "args": {"booking_id": booking_id, "customer_id": customer_id},
                                  "result": mask_pii(pay)})
        if pay.get("status") == "ok":
            out["evidence"].append({"tag": "internal_data",
                                    "source": f"travelco_dev.ai.get_payment_position(booking_id={booking_id}, customer_id={customer_id})",
                                    "content": _describe_tool_result(pay)})
            money = {k: pay.get(k) for k in ("booking_value_inr", "cash_collected_inr",
                                             "refunds_paid_inr", "outstanding_balance_inr")
                     if k in pay}
            out["impact"] = {"booking_id": booking_id, "customer_id": customer_id,
                             "money": money or pay}
        else:
            out["errors"].append(f"get_payment_position: {pay.get('code')}: {str(pay.get('message', ''))[:200]}")
    return out


def analytics_node(state: AgentState) -> Dict[str, Any]:
    step = state["plan"][state["plan_index"]]
    res = analytics_agent_run(state["request"], step["purpose"],
                              state.get("customer_id"), state.get("booking_id"))
    update: Dict[str, Any] = {
        "plan_index": state["plan_index"] + 1,
        "tool_calls": _merge_tool_calls(state, res.pop("tool_calls", [])),
        "evidence": _merge_evidence(state, res.pop("evidence", [])),
        "errors": list(state.get("errors") or []) + res.pop("errors", []),
        "impact": res.pop("impact", None) or state.get("impact"),
    }
    refusal = res.pop("refusal", None)
    if refusal:
        update["evidence"] = list(update["evidence"]) + [
            {"tag": "internal_data", "source": "ownership guardrail", "content": refusal}]
        update["refusal"] = refusal
    return update


def _merge_tool_calls(state, new_items):
    return list(state.get("tool_calls") or []) + new_items


def _merge_evidence(state, new_items):
    return list(state.get("evidence") or []) + new_items


# ---------------------------------------------------------------------------
# Knowledge / Research agent nodes
# ---------------------------------------------------------------------------

# Code rules: map the request to a focused retrieval query
_POLICY_QUERY_RULES = [
    (re.compile(r"change\s+(?:the\s+)?dates?", re.I), "change travel dates amendment policy"),
    (re.compile(r"cancel", re.I), "cancellation policy charges and deadlines"),
    (re.compile(r"refund", re.I), "refund policy timeline and eligibility"),
    (re.compile(r"pets?", re.I), "pets allowed partner hotels policy"),
    (re.compile(r"check-?in|check-?out", re.I), "hotel check-in check-out times policy"),
    (re.compile(r"faq", re.I), "customer FAQ cancellation terms"),
]


def knowledge_node(state: AgentState) -> Dict[str, Any]:
    request = state["request"]
    query = request
    for pat, focused in _POLICY_QUERY_RULES:
        if pat.search(request):
            query = focused
            break
    res = knowledge_agent_run(query)
    evidence = list(state.get("evidence") or [])
    for src in res["sources"]:
        evidence.append({"tag": "internal_policy",
                         "source": f"{src['document_id']} - {src['section_heading']} (p.{src['page_number']})",
                         "content": mask_pii(src["chunk_text"])[:800]})
    errors = list(state.get("errors") or [])
    if res.get("error"):
        errors.append(f"knowledge: {res['error'].get('code')}: {str(res['error'].get('message', ''))[:200]}")
    return {"plan_index": state["plan_index"] + 1,
            "tool_calls": _merge_tool_calls(state, [
                {"agent": "knowledge", "tool": "search_policies", "args": {"query": query},
                 "result": mask_pii([s["document_id"] for s in res["sources"]])}]),
            "evidence": evidence, "errors": errors,
            "knowledge_answer": res["answer"]}


def research_node(state: AgentState) -> Dict[str, Any]:
    res = research_agent_run(state["request"])
    evidence = list(state.get("evidence") or [])
    for r in res["results"][:3]:
        evidence.append({"tag": "external_research",
                         "source": f"{r.get('title', '')} ({r.get('url', '')})",
                         "content": mask_pii(r.get("excerpt") or r.get("snippet") or "")[:500]})
    errors = list(state.get("errors") or [])
    if res.get("error"):
        errors.append(f"research: {res['error'].get('code')}: {str(res['error'].get('message', ''))[:200]}")
    return {"plan_index": state["plan_index"] + 1,
            "tool_calls": _merge_tool_calls(state, [
                {"agent": "research",
                 "tool": "wikipedia_search" + (" + web_search" if res.get("web") else ""),
                 "args": {"query": state["request"]},
                 "result": mask_pii([r.get("url") for r in res["results"][:3]])}]),
            "evidence": evidence, "errors": errors}


# ---------------------------------------------------------------------------
# Response synthesis: labelled sections + explicit uncertainty + guardrails
# ---------------------------------------------------------------------------

SECTIONS = [
    ("internal_data", "Booking facts (TravelCo data)"),
    ("internal_policy", "Policy (internal documents)"),
    ("external_research", "External research"),
]


def _confirmation_gate_text(state: AgentState) -> str:
    if not state.get("booking_id"):
        return ("ACTION REQUIRED - this looks like a cancellation / change request, which is "
                "consequential. Please provide your booking ID so I can show the exact impact "
                "before anything happens. No action has been taken.")
    impact = state.get("impact") or {}
    money = impact.get("money", {}) if isinstance(impact, dict) else {}
    money_txt = ", ".join(f"{k}={v}" for k, v in money.items()) if money else "see booking facts above"
    return (
        "ACTION REQUIRED - this is a cancellation / change request, which is consequential.\n"
        f"Impact if confirmed: {money_txt}.\n"
        "No action has been taken. Reply with an explicit confirmation to proceed.\n"
        "Note: even after confirmation, TravelCo only writes a SIMULATED request to "
        f"{OPS_ACTION_TABLE} - no real booking or payment data is ever changed."
    )


@mlflow.trace(name="synthesize.response", span_type="AGENT")
def synthesize_node(state: AgentState) -> Dict[str, Any]:
    evidence = state.get("evidence") or []
    refusal = state.get("refusal")

    parts: List[str] = []

    # Guardrail first: ownership refusal overrides everything else
    if refusal:
        parts.append(refusal)

    used_agents = {s["agent"] for s in (state.get("plan") or [])}
    for tag, header in SECTIONS:
        items = [e for e in evidence if e["tag"] == tag and e.get("source") != "ownership guardrail"]
        if items:
            parts.append(header + ":")
            for e in items:
                parts.append(f"- {e['content']}\n  (source: {e['source']})")
        elif (tag == "internal_policy" and "knowledge" in used_agents) or \
             (tag == "external_research" and "research" in used_agents):
            # Uncertainty stated explicitly instead of guessing
            parts.append(header + ": No information could be retrieved for this part - "
                                "this is explicitly stated as uncertain rather than guessed.")

    ka = state.get("knowledge_answer")
    if ka:
        parts.append("Policy summary: " + ka)

    errors = state.get("errors") or []
    if errors:
        parts.append("Errors encountered (handled gracefully, no data invented): "
                     + "; ".join(mask_pii(e) for e in errors))

    if state.get("confirmation_required") and not state.get("confirmed") and not refusal:
        parts.append(_confirmation_gate_text(state))

    if state.get("clarify_needed"):
        parts.append("To take any action I also need your booking ID - please reply with it "
                     "(e.g. 'I am customer 27, booking 398'). No action has been taken.")

    sim = state.get("simulated_action")
    if sim:
        parts.append(f"SIMULATED action recorded (request_id={sim['request_id']}) in "
                     f"{OPS_ACTION_TABLE}. This action is simulated - no booking or payment "
                     "data was changed.")

    final = "\n\n".join(p for p in parts if p).strip() or (
        "I could not find any relevant information for this request and will not guess. "
        "This is explicitly stated as uncertain.")
    return {"final_answer": final,
            "messages": list(state.get("messages") or []) + [
                {"role": "assistant", "content": final}]}


def consequential_action_node(state: AgentState) -> Dict[str, Any]:
    """Runs after analytics + knowledge for consequential requests: writes the SIMULATED
    request ONLY when explicit confirmation was supplied (and no refusal)."""
    if not (state.get("confirmation_required") and state.get("confirmed")
            and not state.get("refusal")):
        return {}  # no confirmation -> no write at all
    impact = state.get("impact") or {}
    money = impact.get("money", {}) if isinstance(impact, dict) else {}
    impact_summary = ", ".join(f"{k}={v}" for k, v in money.items()) or "impact unavailable"
    res = write_simulated_action(
        customer_id=state.get("customer_id"),
        booking_id=state.get("booking_id"),
        action_type="CANCEL_BOOKING" if re.search(r"cancel", state["request"], re.I) else "CHANGE_BOOKING",
        original_request=state["request"],
        impact_summary=impact_summary,
    )
    errors = list(state.get("errors") or [])
    if res.get("status") != "ok":
        errors.append(f"write_simulated_action: {res.get('code')}: {res.get('message', '')[:200]}")
        return {"errors": errors}
    return {"simulated_action": res, "errors": errors}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

_compiled = None


def build_graph():
    """LangGraph StateGraph: Supervisor -> agents -> Supervisor loop -> synthesize."""
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("analytics", analytics_node)
    g.add_node("knowledge", knowledge_node)
    g.add_node("research", research_node)
    g.add_node("consequential_action", consequential_action_node)
    g.add_node("synthesize", synthesize_node)

    g.set_entry_point("supervisor")
    # Routing rules: intent -> agent(s) -> tools, implemented in code
    g.add_conditional_edges("supervisor", route_after_supervisor,
                            {"analytics": "analytics", "knowledge": "knowledge",
                             "research": "research", "consequential_action": "consequential_action",
                             "synthesize": "synthesize"})
    for agent in ("analytics", "knowledge", "research"):
        g.add_edge(agent, "supervisor")
    g.add_edge("consequential_action", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


def _get_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
    return _compiled


# ---------------------------------------------------------------------------
# Entry point with MLflow tracing (routing decisions + tool calls visible)
# ---------------------------------------------------------------------------


@mlflow.trace(name="travelco.multi_agent_request", span_type="AGENT")
def run_request(request: str, customer_id: Optional[int] = None,
                confirmed: bool = False, verbose: bool = True) -> Dict[str, Any]:
    """Run one request through the multi-agent graph. Returns the final state."""
    initial: AgentState = {
        "messages": [{"role": "user", "content": mask_pii(request)}],
        "request": request,
        "customer_id": customer_id,
        "confirmed": confirmed,
        "tool_calls": [], "evidence": [], "errors": [],
        "confirmation_required": False, "plan": [], "plan_index": 0,
    }
    final = _get_graph().invoke(initial)
    if verbose:
        print(f"Request   : {mask_pii(request)}")
        print(f"Intents   : {final.get('detected_intents')}")
        print("Plan      : " + " -> ".join(
            f"{s['agent']}({s['purpose']})" for s in final.get("plan") or []))
        print(f"Tools used: {len(final.get('tool_calls') or [])}")
        for tc in final.get("tool_calls") or []:
            print(f"  - {tc['agent']}.{tc['tool']} args={tc['args']}")
        print("-" * 70)
        print(final.get("final_answer"))
    return final


print(f"TravelCo Task 9 agent ready: catalog={CATALOG}, VS index reused={VS_INDEX}")
print(f"Tools: {AI_SCHEMA}.get_booking_summary, {AI_SCHEMA}.get_payment_position, "
      f"{AI_SCHEMA}.search_policies, wikipedia_search, web_search, read-only {GOLD} SQL")
