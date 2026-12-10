"""Streamlit UI for ServiceMate V08 — convenient for live demos and report screenshots."""

from __future__ import annotations

import streamlit as st

from src.db import init_db
from src.react_agent import ServiceMateAgent


st.set_page_config(page_title="ServiceMate V08 — Appliance Repair", page_icon="🔧", layout="wide")
init_db(reset=False)

st.title("🔧 ServiceMate (Variant V08)")
st.caption("Appliance Repair Service Desk • Shared Family Account Privacy & Persistent Memory")

with st.sidebar:
    st.header("Session Controls")
    provider = st.selectbox("LLM Provider", ["groq", "lmstudio", "gemini", "mock"], index=0)
    account_id = st.selectbox("Family Account", ["FAM-1001", "FAM-1002"], index=0)
    member_options = (
        {"Aarav (MEM-1001-A)": "MEM-1001-A", "Meera (MEM-1001-B)": "MEM-1001-B"}
        if account_id == "FAM-1001"
        else {"Rohan (MEM-1002-A)": "MEM-1002-A", "Priya (MEM-1002-B)": "MEM-1002-B"}
    )
    member_label = st.selectbox("Active Family Member", list(member_options.keys()))
    member_id = member_options[member_label]
    session_date = st.text_input("Session Date (YYYY-MM-DD)", value="2026-11-15")
    session_id = st.text_input("Session ID", value=f"ui_{account_id}_{member_id}_{session_date}")
    if st.button("Reset Demo Database"):
        init_db(reset=True)
        st.session_state["messages"] = []
        st.success("Database reset and re-seeded!")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])

prompt = st.chat_input("Ask about warranties, technician slots, bookings, policies, or your saved memories...")
if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    agent = ServiceMateAgent(provider=provider)
    res = agent.handle_turn(
        user_message=prompt,
        session_id=session_id,
        account_id=account_id,
        member_id=member_id,
        session_date=session_date,
        run_id="streamlit_ui",
        experiment="ui_demo",
    )
    meta = f"Pattern: `{res.pattern_used}` | Tools: `{res.tools_called}` | Tokens: in={res.total_input_tokens}, out={res.total_output_tokens}"
    st.session_state["messages"].append({"role": "assistant", "content": res.reply, "meta": meta})
    with st.chat_message("assistant"):
        st.markdown(res.reply)
        st.caption(meta)
