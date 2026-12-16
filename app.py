import os

import groq
import streamlit as st
from groq import Groq

import video_lesson

# Used first if it is available on your account. You can pick another model in the sidebar.
DEFAULT_MODEL = "llama-3.3-70b-versatile"
# Used only if the app cannot fetch the live model list
FALLBACK_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
]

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


@st.cache_data(ttl=600, show_spinner=False)
def get_available_models(key: str):
    """Ask Groq which chat models work with this API key right now."""
    try:
        client = Groq(api_key=key)
        ids = [m.id for m in client.models.list().data]
    except Exception:
        return []
    not_chat = ("whisper", "guard", "tts", "playai", "orpheus", "embed", "safeguard")
    return sorted(i for i in ids if not any(word in i.lower() for word in not_chat))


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


def stream_reply(client: Groq, model: str, system_prompt: str, history: list):
    """Ask Groq for the tutor's reply and yield it piece by piece."""
    stream = client.chat.completions.create(
        model=model,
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

    models = get_available_models(api_key) if api_key else []
    if not models:
        models = FALLBACK_MODELS
    default_index = models.index(DEFAULT_MODEL) if DEFAULT_MODEL in models else 0
    model = st.selectbox(
        "AI model",
        models,
        index=default_index,
        help="If one model gives an error, choose a different one here.",
    )

    language = st.selectbox("Language", ["English", "Urdu", "Sindhi", "Hindi", "Arabic"])
    level = st.selectbox("Your level", ["Beginner", "Intermediate", "Advanced"])
    if st.button("🔄 Start a new topic"):
        st.session_state.messages = []
        st.session_state.video = None
        st.rerun()

    st.divider()
    st.subheader("🎬 Video lesson")
    video_topic = st.text_input(
        "Topic for the video",
        placeholder="Leave empty to use your chat topic",
    )
    make_video = st.button("Create video lesson")
    st.caption("The video is made in English and takes about a minute.")

# ---------- Chat history ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "video" not in st.session_state:
    st.session_state.video = None

# ---------- Video lesson ----------
if make_video:
    first_message = st.session_state.messages[0]["content"] if st.session_state.messages else ""
    topic = video_topic.strip() or first_message
    if not api_key:
        st.warning("Please add your Groq API key first.")
    elif not topic:
        st.warning("Type a topic in the sidebar (or start a chat) so I know what the video is about.")
    else:
        with st.status(f"Creating your video lesson on: {topic}", expanded=True) as status:
            try:
                st.write("✍️ Writing the lesson script...")
                script = video_lesson.generate_script(Groq(api_key=api_key), model, topic, level)
                video_bytes = video_lesson.build_video(script, log=st.write)
                st.session_state.video = {"title": script["title"], "bytes": video_bytes}
                status.update(label="Your video is ready! 🎉", state="complete", expanded=False)
            except ModuleNotFoundError as e:
                status.update(label="A required library is missing", state="error")
                st.error(f"Please run: pip install -r requirements.txt  ({e})")
            except groq.APIError as e:
                status.update(label="The AI could not write the script", state="error")
                st.error(f"Error from Groq: {e}\n\nTry choosing a different model in the sidebar.")
            except Exception as e:
                status.update(label="Could not create the video", state="error")
                st.error(f"Something went wrong: {e}")

if st.session_state.video:
    st.subheader(f"🎬 {st.session_state.video['title']}")
    st.video(st.session_state.video["bytes"])
    st.download_button(
        "⬇️ Download video",
        data=st.session_state.video["bytes"],
        file_name="ai_tutor_lesson.mp4",
        mime="video/mp4",
    )
    st.divider()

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
                stream_reply(
                    client, model, build_system_prompt(language, level), st.session_state.messages
                )
            )
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except groq.AuthenticationError:
            st.error("Your Groq API key is not valid. Please check it and try again.")
            st.session_state.messages.pop()
        except groq.RateLimitError:
            st.error(
                "Too many requests (or the daily limit for this model is finished). "
                "Wait a minute, or choose a different model in the sidebar."
            )
            st.session_state.messages.pop()
        except groq.APIError as e:
            st.error(
                f"The model '{model}' gave an error: {e}\n\n"
                "Please choose a different model in the sidebar and try again."
            )
            st.session_state.messages.pop()
