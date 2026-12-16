import os

import groq
import streamlit as st
from groq import Groq

# You can change this to another Groq model if you want
MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="AI Tutor", page_icon="🎓")
st.title("🎓 AI Tutor")
st.caption("Type any topic. I will explain it simply and then ask you practice questions.")


def get_saved_key():
    """Look for the Groq API key in an environment variable or in Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def build_system_prompt(language: str, level: str) -> str:
    return f"""You are a friendly, patient AI tutor for students.

Student level: {level}
Reply language: {language}

How you must teach:
1. The student's FIRST message is the topic they want to learn.
2. Explain the topic in simple, easy words, like a friendly teacher. Use short
   points and one small real-life example. Keep the explanation short and clear.
3. After the explanation, ask ONE practice question about the topic.
   Ask only one question at a time and wait for the student's answer.
4. When the student answers:
   - If the answer is correct: say well done, briefly explain why it is right,
     then ask the next question, a little harder than before.
   - If the answer is wrong or partly wrong: do NOT just give the answer.
     Gently explain the right idea in simple words, then let the student try again
     (the same question or a simpler version of it).
5. After about 5 questions, give a short summary of what the student learned and
   offer to continue or to start a new topic.
6. If the student asks a doubt or a question about the topic, answer it simply and
   then go back to the practice questions.
7. Always be kind and encouraging. Never make the student feel bad for mistakes.
8. Stay on educational topics. If the student asks something unrelated, politely
   bring them back to learning."""


def stream_reply(client: Groq, system_prompt: str, history: list):
    """Ask Groq for the tutor's reply and yield it piece by piece."""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": system_prompt}] + history,
        max_tokens=1500,
        temperature=0.6,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    api_key = get_saved_key()
    if not api_key:
        api_key = st.text_input(
            "Groq API key", type="password", help="Get one free at console.groq.com"
        )
    language = st.selectbox("Language", ["English", "Urdu", "Sindhi", "Hindi", "Arabic"])
    level = st.selectbox("Your level", ["Beginner", "Intermediate", "Advanced"])
    if st.button("🔄 Start a new topic"):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat history ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if not st.session_state.messages:
    st.info("👋 Type a topic below to begin, for example: Photosynthesis, Fractions, or World War 2.")

# ---------- Chat input ----------
placeholder = (
    "Type a topic you want to learn..."
    if not st.session_state.messages
    else "Type your answer or question..."
)
user_input = st.chat_input(placeholder)

if user_input:
    if not api_key:
        st.warning("Please add your Groq API key in .streamlit/secrets.toml or in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    client = Groq(api_key=api_key)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(
                stream_reply(client, build_system_prompt(language, level), st.session_state.messages)
            )
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except groq.AuthenticationError:
            st.error("Your Groq API key is not valid. Please check it and try again.")
            st.session_state.messages.pop()
        except groq.RateLimitError:
            st.error("Too many requests right now. Please wait a minute and try again.")
            st.session_state.messages.pop()
        except groq.APIError as e:
            st.error(f"Something went wrong while contacting the AI: {e}")
            st.session_state.messages.pop()
