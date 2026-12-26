"""Build the reels: python promo/make.py [part of a name] [--preview]

Voice: Windows' offline voices. Music: generated here, so nothing is licensed from anyone.
Needs: playwright with Chromium or Chrome, imageio-ffmpeg, numpy.
"""
import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
FPS, RATE = 30, 44100
p = argparse.ArgumentParser()
p.add_argument("name", nargs="?", default="")
p.add_argument("--voice", default="Heera")
p.add_argument("--preview", action="store_true", help="one still per scene instead of a video")
args = p.parse_args()


def speak(scenes, folder):
    listing = folder / "lines.txt"
    listing.write_text("\n".join(f"{folder / f'{i}.wav'}\t{s['say']}" for i, s in enumerate(scenes)), encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "voice.ps1"),
                    "-List", str(listing), "-Voice", args.voice], check=True)
    clips = []
    for i in range(len(scenes)):
        with wave.open(str(folder / f"{i}.wav")) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768
            rate = w.getframerate()
        loud = np.flatnonzero(abs(x) > 0.01)  # trim the silence around each line
        x = x[max(loud[0] - rate // 50, 0):loud[-1] + rate // 12]
        clips.append(np.interp(np.arange(0, len(x) / rate, 1 / RATE), np.arange(len(x)) / rate, x))
    return clips


def music(seconds, cuts):
    """A 112 bpm beat: kick, hat, bass and soft chords, with a sweep into every cut."""
    n, rng = int(seconds * RATE), np.random.default_rng(1)
    out, beat = np.zeros(n + RATE), 60 / 112
    tone = lambda f, d: np.sin(2 * np.pi * f * np.arange(int(d * RATE)) / RATE)  # noqa: E731
    fade = lambda x, k: x * np.exp(-k * np.arange(len(x)) / RATE)                # noqa: E731

    def add(x, at, gain):
        i = int(at * RATE)
        if 0 <= i < n:
            out[i:i + len(x)] += gain * x[:len(out) - i]
    tt = np.arange(int(.25 * RATE)) / RATE
    kick = np.sin(2 * np.pi * (48 * tt + 9 * (1 - np.exp(-tt * 28)))) * np.exp(-tt * 14)
    hat = fade(np.diff(rng.normal(size=int(.06 * RATE) + 1)), 70)
    chords = [(55.0, (220, 261.6, 329.6)), (43.65, (174.6, 220, 261.6)), (65.4, (196, 261.6, 329.6)), (49.0, (196, 246.9, 293.7))]
    for b in range(int(seconds / beat) + 1):
        root, notes = chords[(b // 4) % 4]
        add(kick, b * beat, .8)
        add(hat, (b + .5) * beat, .1)
        add(fade(tone(root * 2, beat * .45), 6), (b + .5) * beat, .35)
        if b % 4 == 0:
            for f in notes:
                x = tone(f, beat * 4)
                add(x * np.sin(np.pi * np.arange(len(x)) / len(x)), b * beat, .07)
    for c in cuts:
        x = np.convolve(rng.normal(size=int(.3 * RATE)), np.ones(12) / 12, "same") * np.linspace(0, 1, int(.3 * RATE)) ** 3
        add(x, c - .3, .5)
    out = out[:n]
    out[-RATE:] *= np.linspace(1, 0, RATE)
    return out / abs(out).max()


def build(name, reel, page, out):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clips, t, scenes = speak(reel["scenes"], tmp), 0.0, []
        for s, clip in zip(reel["scenes"], clips):
            voice = len(clip) / RATE
            length = max(voice + (1.1 if s["type"] == "cta" else .28), 2.6 if s["type"] in {"facts", "type"} else 1.4)
            scenes.append({**s, "start": t, "end": t + length, "voice": voice})
            t += length
        page.evaluate("s => load(s)", scenes)
        if args.preview:
            for i, s in enumerate(scenes):
                page.evaluate("t => seek(t)", s["start"] + (s["end"] - s["start"]) * .8)
                page.screenshot(path=out / f"{name}-{i}.jpg", type="jpeg", quality=70)
            print(name, round(t, 1), "s")
            return
        speech = np.zeros(int(t * RATE) + RATE)
        for s, clip in zip(scenes, clips):
            i = int((s["start"] + .05) * RATE)
            speech[i:i + len(clip)] += clip / abs(clip).max()
        speech = speech[:int(t * RATE)]
        talking = np.convolve(abs(speech) > .02, np.ones(RATE // 5) / (RATE // 5), "same")
        mix = .85 * speech + music(t, [s["start"] for s in scenes[1:]])[:len(speech)] * (.24 - .13 * np.clip(talking * 2, 0, 1))
        with wave.open(str(tmp / "mix.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)  # noqa: E702
            w.writeframes((np.clip(mix / abs(mix).max() * .95, -1, 1) * 32767).astype(np.int16).tobytes())
        ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS),
                               "-c:v", "mjpeg", "-i", "-", "-i", str(tmp / "mix.wav"), "-af", "loudnorm=I=-14:TP=-1.5", "-ar", "48000",
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                               "-movflags", "+faststart", "-shortest", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
        for f in range(int(t * FPS)):
            page.evaluate("t => seek(t)", f / FPS)
            ff.stdin.write(page.screenshot(type="jpeg", quality=88))
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
        print(name, round(t, 1), "s", round((out / f"{name}.mp4").stat().st_size / 1e6, 1), "MB", flush=True)


out = HERE / ("preview" if args.preview else "out")
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    try:
        browser = pw.chromium.launch()
    except Exception:
        browser = pw.chromium.launch(channel="chrome")
    for name, reel in json.loads((HERE / "scripts.json").read_text(encoding="utf-8")).items():
        if args.name in name:
            page = browser.new_page(viewport={"width": 1080, "height": 1920})
            page.goto((HERE / "reel.html").as_uri())
            build(name, reel, page, out)
            page.close()
    browser.close()
