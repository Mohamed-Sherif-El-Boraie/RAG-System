import streamlit as st
import requests

# --- CONFIGURATION ---
API_URL = "http://localhost:8000/ask"
st.set_page_config(page_title="Digital Hub AI", page_icon="🤖", layout="wide")

SUGGESTIONS = [
    "tell me about employee code of conduct",
    "What is the company policy on discrimination",
    "What happens if I get an unsatisfactory performance rating?",
    "What are the core working hours for remote employees?",
]

# --- CSS FOR STYLING ---
st.markdown("""
    <style>
    .stChatMessage { padding: 10px; border-radius: 10px; }
    .stButton button { width: 100%; }
    </style>
""", unsafe_allow_html=True)

# --- HEADER ---
st.title("🤖 Digital Hub AI Assistant")
st.caption("RAG System powered by Ollama & LangChain Framework")

# --- SIDEBAR ---
with st.sidebar:
    st.header("System Status")
    if st.button("Check API Connectivity"):
        try:
            r = requests.get("http://localhost:8000/")
            if r.status_code == 200:
                st.success("API is Online! 🟢")
            else:
                st.error("API returned an error 🔴")
        except:
            st.error("API is Offline 🔴")

# --- CHAT HISTORY STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- DISPLAY PREVIOUS CHAT ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
            with st.expander("📚 Source Documents"):
                for source in message["sources"]:
                    st.markdown(f"**📄 {source['source']}**")
                    st.caption(f"Section: {source['section']}")
        if "context" in message:
            with st.expander("🛠️ Debug Context (Raw Text)"):
                st.text(message["context"])

# --- SUGGESTION BUTTONS (place ONCE, not inside the loop) ---
st.markdown("**Suggestions:**")
cols = st.columns(2)
for i, s in enumerate(SUGGESTIONS):
    if cols[i % 2].button(s, use_container_width=True):
        st.session_state.pending_prompt = s
        st.rerun()

# --- CHAT INPUT (typed OR clicked suggestion) ---
prompt = st.session_state.pop("pending_prompt", None) or st.chat_input(
    "Ask a question about your documents..."
)

if prompt:
    # 1) Display User Message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2) Call Backend API
    with st.chat_message("assistant"):
        with st.spinner("Analyzing documents..."):
            try:
                response = requests.post(API_URL, json={"query": prompt})

                if response.status_code == 200:
                    data = response.json()
                    answer = data["final_answer"]
                    sources = data.get("source_references", [])
                    context = data.get("context", "")

                    # Display Answer
                    st.markdown(answer)

                    # Display Sources
                    if sources:
                        with st.expander("📚 Source References"):
                            for idx, src in enumerate(sources):
                                st.markdown(f"**{idx+1}. {src['source']}**")
                                st.text(f"Section: {src['section']}")
                                st.divider()

                    # Debug Context
                    with st.expander("🛠️ Debug Context (Raw Text)"):
                        st.text(context)

                    # Save to History
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "context": context
                    })

                else:
                    st.error(f"Server Error: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Could not connect to the backend. Is 'main.py' running?")
