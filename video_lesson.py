"""
Makes a short narrated video lesson for any topic.

Steps:
1. The AI (Groq) writes a script: slides with short points + narration text.
2. Each slide is drawn as a picture (Pillow).
3. The narration is turned into a voice (gTTS).
4. ffmpeg joins the pictures and voices into one MP4 video.
"""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import groq
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1280, 720
BG_COLOR = (15, 23, 42)
ACCENT = (56, 189, 248)
TITLE_COLOR = (255, 255, 255)
TEXT_COLOR = (226, 232, 240)
MUTED = (148, 163, 184)


# ---------------------------------------------------------------- 1. Script
def generate_script(client, model: str, topic: str, level: str) -> dict:
    """Ask the AI to write the video script as JSON."""
    prompt = f"""Create a short educational video script that teaches this topic: "{topic}".
Student level: {level}. Language: English.

Return ONLY valid JSON in exactly this shape:
{{"title": "video title", "slides": [{{"heading": "slide heading", "bullets": ["point 1", "point 2", "point 3"], "narration": "what the teacher says"}}]}}

Rules:
- 5 to 6 slides. Slide 1 introduces the topic. The last slide is a short recap.
- Each slide has 2 to 4 bullet points, each under 12 words.
- "narration" is 2 to 3 simple sentences spoken by a friendly teacher that explain the slide.
- Include one real-life example somewhere in the lesson.
- Do not use markdown, emojis or special symbols."""

    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": "You write clear, simple school lessons. You reply with JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
        max_tokens=2500,
    )
    try:
        resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except groq.BadRequestError:
        # Some models do not support JSON mode, so try again without it
        resp = client.chat.completions.create(**kwargs)

    text = resp.choices[0].message.content or ""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("The AI did not return a valid script. Please try again.")
    data = json.loads(match.group(0))

    slides = []
    for s in data.get("slides", []):
        heading = str(s.get("heading", "")).strip()
        narration = str(s.get("narration", "")).strip()
        bullets = [str(b).strip() for b in s.get("bullets", []) if str(b).strip()][:4]
        if heading and narration:
            slides.append({"heading": heading, "bullets": bullets, "narration": narration})
    if len(slides) < 2:
        raise ValueError("The script was too short. Please try again.")
    return {"title": str(data.get("title") or topic).strip(), "slides": slides}


# ---------------------------------------------------------------- 2. Slides
def _load_font(size: int, bold: bool = False):
    names = (
        ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "Helvetica.ttc"]
        if bold
        else ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "Helvetica.ttc"]
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)  # needs Pillow 10.1 or newer


def _wrap(draw, text: str, font, max_width: int):
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if draw.textlength(test, font=font) <= max_width:
            line = test
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def render_slide(slide: dict, number: int, total: int, video_title: str, path: Path):
    img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
    d = ImageDraw.Draw(img)

    # side accent bar + footer
    d.rectangle([0, 0, 18, HEIGHT], fill=ACCENT)
    d.text((70, HEIGHT - 55), video_title[:60], font=_load_font(24), fill=MUTED)
    d.text((WIDTH - 140, HEIGHT - 55), f"{number} / {total}", font=_load_font(24), fill=MUTED)

    # heading
    title_font = _load_font(58, bold=True)
    y = 70
    for line in _wrap(d, slide["heading"], title_font, WIDTH - 160)[:2]:
        d.text((70, y), line, font=title_font, fill=TITLE_COLOR)
        y += 74
    d.rectangle([70, y + 8, 250, y + 14], fill=ACCENT)
    y += 50

    # bullet points
    bullet_font = _load_font(38)
    line_h = 50
    for bullet in slide["bullets"]:
        lines = _wrap(d, bullet, bullet_font, WIDTH - 220)
        if y + line_h * len(lines) > HEIGHT - 90:
            break
        d.ellipse([74, y + 17, 90, y + 33], fill=ACCENT)
        for line in lines:
            d.text((115, y), line, font=bullet_font, fill=TEXT_COLOR)
            y += line_h
        y += 18

    img.save(path)


# ---------------------------------------------------------------- 3 + 4. Voice and video
def _make_voice(text: str, path: Path):
    from gtts import gTTS  # imported here so the rest works even if gTTS is missing

    gTTS(text=text, lang="en").save(str(path))


def _run(cmd: list):
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or b"").decode(errors="ignore")[-600:]
        raise RuntimeError(f"Video tool (ffmpeg) failed:\n{tail}") from e


def build_video(script: dict, log=print, voice_maker=_make_voice) -> bytes:
    """Turn the script into an MP4 and return it as bytes."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    work = Path(tempfile.mkdtemp(prefix="tutor_video_"))
    try:
        slides = script["slides"]
        total = len(slides)
        parts = []
        for i, slide in enumerate(slides, start=1):
            log(f"🎨 Slide {i} of {total}: drawing and recording the voice...")
            png = work / f"slide_{i}.png"
            mp3 = work / f"slide_{i}.mp3"
            part = work / f"part_{i}.mp4"

            render_slide(slide, i, total, script["title"], png)
            voice_maker(slide["narration"], mp3)

            _run([
                ffmpeg, "-y",
                "-loop", "1", "-framerate", "24", "-i", str(png),
                "-i", str(mp3),
                "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
                "-shortest", str(part),
            ])
            parts.append(part)

        log("🎞️ Joining all slides into one video...")
        list_file = work / "parts.txt"
        list_file.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        final = work / "lesson.mp4"
        _run([
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c", "copy", "-movflags", "+faststart", str(final),
        ])
        return final.read_bytes()
    finally:
        shutil.rmtree(work, ignore_errors=True)
