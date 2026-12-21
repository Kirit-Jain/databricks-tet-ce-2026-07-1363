"""
Travel & Hospitality Intelligence Assistant - Databricks App (Task 12).

Streamlit chat interface over the multi-agent serving endpoint (Task 11).
- The endpoint name is read from the app configuration (app.yaml -> ENDPOINT_NAME), never hard-coded.
- The app authenticates as its own service principal: the Databricks Apps runtime injects
  OAuth credentials as environment variables (DATABRICKS_HOST / DATABRICKS_CLIENT_ID /
  DATABRICKS_CLIENT_SECRET) and WorkspaceClient picks them up automatically. No tokens in code.
- Every response displays: the answer, its sources grouped by evidence type,
  the agents and tools used, and clear status / error messages (timeout,
  permission, unavailable tool, etc.).
"""

import json
import os
import time
from collections import OrderedDict

import requests
import streamlit as st
from databricks.sdk import WorkspaceClient

# ----------------------------------------------------------------- config --
ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "").strip()
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "120"))

st.set_page_config(
    page_title="Travel & Hospitality Intelligence Assistant",
    page_icon="🧭",
    layout="wide",
)

EVIDENCE_ORDER = ["internal_data", "internal_policy", "external_research"]
EVIDENCE_LABELS = {
    "internal_data": "Internal data (bookings, payments)",
    "internal_policy": "Internal policy documents",
    "external_research": "External research",
}


# ------------------------------------------------------------------ auth ---
@st.cache_resource
def get_workspace_client() -> WorkspaceClient:
    """WorkspaceClient using the app's own service principal.

    In a Databricks App the runtime injects the app service principal's OAuth
    credentials via environment variables; WorkspaceClient reads them
    automatically. No token is ever stored in code or app.yaml.
    """
    return WorkspaceClient()


def call_endpoint(question: str):
    """POST the question to the serving endpoint.

    Uses a raw HTTP call instead of SDK .query() because the SDK response
    parser fails on agent payloads that are not OpenAI-shaped.
    Returns (payload_dict_or_None, user_facing_error_or_None).
    """
    client = get_workspace_client()
    host = client.config.host.rstrip("/")
    url = f"{host}/api/2.0/serving-endpoints/{ENDPOINT_NAME}/invocations"
    headers = dict(client.config.authenticate())
    headers["Content-Type"] = "application/json"
    body = {"messages": [{"role": "user", "content": question}]}

    try:
        response = requests.post(
            url, headers=headers, json=body, timeout=REQUEST_TIMEOUT_SECONDS
        )
    except requests.exceptions.Timeout:
        return None, (
            f"The endpoint '{ENDPOINT_NAME}' did not respond within "
            f"{REQUEST_TIMEOUT_SECONDS:g}s. It may be scaled to zero or "
            "overloaded - try again in a moment."
        )
    except requests.exceptions.RequestException as exc:
        return None, f"Could not reach endpoint '{ENDPOINT_NAME}': {exc}"

    if response.status_code != 200:
        hint = ""
        if response.status_code == 403:
            hint = " The app's service principal needs CAN_QUERY on this endpoint."
        elif response.status_code == 404:
            hint = " Check that ENDPOINT_NAME in app/app.yaml matches the deployed endpoint."
        elif response.status_code == 429:
            hint = " The endpoint is rate limited; retry shortly."
        elif response.status_code >= 500:
            hint = " The endpoint returned a server error; it may be starting up or a tool may be unavailable."
        try:
            detail = json.dumps(response.json())[:500]
        except ValueError:
            detail = response.text[:500]
        return None, f"Endpoint returned HTTP {response.status_code}.{hint} Details: {detail}"

    try:
        return response.json(), None
    except ValueError:
        return {"raw_text": response.text}, None


# ---------------------------------------------------------------- parsing --
def extract_answer(payload):
    """Pull the human-readable answer out of a flexible agent payload."""
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in ("final_answer", "answer", "response", "content", "result", "text"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            for message in reversed(messages):
                if isinstance(message, dict) and message.get("role") in (None, "assistant"):
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        return content
                    if isinstance(content, list):
                        parts = [
                            chunk.get("text", "")
                            for chunk in content
                            if isinstance(chunk, dict)
                        ]
                        joined = "\n".join(part for part in parts if part)
                        if joined.strip():
                            return joined
        if "raw_text" in payload:
            return str(payload["raw_text"])
    return json.dumps(payload, indent=2)[:4000]


def group_sources(payload):
    """Return OrderedDict evidence_type -> list of source labels."""
    groups = OrderedDict((key, []) for key in EVIDENCE_ORDER)
    evidence = []
    if isinstance(payload, dict):
        evidence = payload.get("evidence") or payload.get("sources") or []
    if isinstance(evidence, dict):
        evidence = evidence.get("items", [])
    for item in evidence or []:
        if isinstance(item, str):
            groups["external_research"].append(item)
            continue
        if not isinstance(item, dict):
            continue
        etype = str(item.get("evidence_type") or item.get("type") or "other").lower()
        source = (
            item.get("source")
            or item.get("document_id")
            or item.get("title")
            or item.get("citation")
            or ""
        )
        label = str(source) if source else json.dumps(item)[:200]
        key = etype if etype in groups else "other"
        groups.setdefault(key, []).append(label)
    return {key: labels for key, labels in groups.items() if labels}


def agents_and_tools(payload):
    """Return (agents_used, tools_used) lists from the agent state."""
    agents, tools = [], []
    if isinstance(payload, dict):
        raw_agents = (
            payload.get("agents_used") or payload.get("agents") or payload.get("detected_intents") or []
        )
        if isinstance(raw_agents, str):
            raw_agents = [raw_agents]
        agents = [str(agent) for agent in raw_agents]
        raw_tools = payload.get("tools_used") or payload.get("tool_calls") or payload.get("tools") or []
        if isinstance(raw_tools, str):
            raw_tools = [raw_tools]
        for item in raw_tools:
            if isinstance(item, dict):
                name = item.get("name") or item.get("tool") or item.get("tool_name")
                tools.append(str(name) if name else json.dumps(item)[:120])
            else:
                tools.append(str(item))
    return agents, tools


# -------------------------------------------------------------- rendering --
def render_message(message):
    role = message.get("role", "assistant")
    with st.chat_message(role):
        if role != "assistant":
            st.markdown(message.get("content", ""))
            return

        if message.get("status") == "error":
            st.error(message.get("error", "Unknown error."))
            st.caption(f"Status: error · {message.get('elapsed_seconds', 0):.1f}s")
            return

        content = message.get("content", "")
        if content:
            st.markdown(content)
        else:
            st.warning(message.get("error", "No answer text was returned."))

        for warning in message.get("warnings") or []:
            st.warning(f"Agent reported: {warning}")

        sources = message.get("sources") or {}
        agents = message.get("agents") or []
        tools = message.get("tools") or []
        with st.expander("Evidence, agents & tools", expanded=bool(sources)):
            st.markdown("**Sources by evidence type**")
            if sources:
                for etype, labels in sources.items():
                    label = EVIDENCE_LABELS.get(etype, etype.replace("_", " ").title())
                    st.markdown(f"- **{label}**")
                    for source in sorted(set(labels)):
                        st.markdown(f"  - {source}")
            else:
                st.caption("No sources were returned for this response.")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Agents used**")
                st.write(", ".join(agents) if agents else "—")
            with col2:
                st.markdown("**Tools used**")
                st.write(", ".join(tools) if tools else "—")
        st.caption(f"Status: {message.get('status')} · {message.get('elapsed_seconds', 0):.1f}s")


# ------------------------------------------------------------------- app ---
st.title("🧭 Travel & Hospitality Intelligence Assistant")
st.caption(
    "Ask about bookings, payments, travel policies, or research questions — "
    "answered by the multi-agent assistant."
)

if not ENDPOINT_NAME:
    st.error(
        "Configuration error: ENDPOINT_NAME is not set. "
        "Set it in app/app.yaml under env (the Task 11 serving endpoint name), "
        "redeploy the app, and try again."
    )

with st.sidebar:
    st.header("Configuration")
    st.markdown(f"**Endpoint:** `{ENDPOINT_NAME or '(not set)'}`")
    st.markdown(f"**Request timeout:** {REQUEST_TIMEOUT_SECONDS:g}s")
    st.caption(
        "The app authenticates as its own service principal via OAuth injected "
        "by the Databricks Apps runtime. No tokens are stored in code."
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    render_message(message)

if prompt := st.chat_input("Ask a question...", disabled=not ENDPOINT_NAME):
    user_message = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.chat_message("assistant"):
        started = time.time()
        with st.spinner("Agents working..."):
            payload, error = call_endpoint(prompt)
        elapsed = time.time() - started

        if error:
            assistant_message = {
                "role": "assistant",
                "content": "",
                "status": "error",
                "error": error,
                "elapsed_seconds": elapsed,
            }
        else:
            answer = extract_answer(payload)
            agents, tools = agents_and_tools(payload)
            sources = group_sources(payload)
            state_errors = payload.get("errors") if isinstance(payload, dict) else None
            assistant_message = {
                "role": "assistant",
                "content": answer,
                "status": "ok" if answer.strip() else "empty",
                "sources": sources,
                "agents": agents,
                "tools": tools,
                "warnings": state_errors if isinstance(state_errors, list) else [],
                "elapsed_seconds": elapsed,
            }
            if not answer.strip():
                assistant_message["error"] = (
                    "The endpoint responded but no answer text could be extracted."
                )
        st.session_state.messages.append(assistant_message)
        render_message(assistant_message)
