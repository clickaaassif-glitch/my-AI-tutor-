import os

import anthropic
import streamlit as st

# Change this if you want to use a different Claude model
MODEL = "claude-sonnet-5-5"

st.set_page_config(page_title="AI Tutor", page_icon="🎓")
st.title("🎓 AI Tutor")
st.caption("Type any topic. I will explain it simply and then ask you practice questions.")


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


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    api_key = os.getenv("ANTHROPIC_API_KEY") or st.text_input(
        "Anthropic API key", type="password", help="Get one at console.anthropic.com"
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
        st.warning("Please enter your Anthropic API key in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    client = anthropic.Anthropic(api_key=api_key)

    with st.chat_message("assistant"):
        try:
            with client.messages.stream(
                model=MODEL,
                max_tokens=1500,
                system=build_system_prompt(language, level),
                messages=st.session_state.messages,
            ) as stream:
                reply = st.write_stream(stream.text_stream)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except anthropic.AuthenticationError:
            st.error("Your API key is not valid. Please check it and try again.")
            st.session_state.messages.pop()
        except anthropic.APIError as e:
            st.error(f"Something went wrong while contacting the AI: {e}")
            st.session_state.messages.pop()
