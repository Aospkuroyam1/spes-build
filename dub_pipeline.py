"""Dub pipeline helpers: SRT -> segments -> translate -> TTS -> concat.

Modes:
  parse      segments.json (from Whisper SRT) -> segments.txt (one per line)
  translate  segments.txt -> vi-segments.txt (Google Translate via deep-translator)
  tts        vi-segments.txt -> seg-000.wav ... + concat.txt (VieNeu)
  subs       segments.json + vi-segments.txt -> vi.srt (original timings)
"""

import json
import re
import sys
import time


def parse_srt(path):
    text = open(path, encoding="utf-8").read()
    blocks = re.split(r"\n\s*\n", text.strip())
    segs = []
    for b in blocks:
        lines = [l for l in b.strip().splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        m = re.match(r"(\d\d:\d\d:\d\d[,.]\d+)\s+-->\s+(\d\d:\d\d:\d\d[,.]\d+)", lines[1])
        if not m:
            continue
        segs.append({"start": m.group(1), "end": m.group(2), "text": " ".join(lines[2:]).strip()})
    return segs


def load_lines(path):
    return [l for l in open(path, encoding="utf-8").read().splitlines()]


def mode_parse():
    segs = parse_srt("transcript.srt")
    with open("segments.json", "w", encoding="utf-8") as f:
        json.dump(segs, f, ensure_ascii=False, indent=1)
    with open("segments.txt", "w", encoding="utf-8") as f:
        for s in segs:
            f.write(s["text"].replace("\n", " ") + "\n")
    print(f"parsed {len(segs)} segments")


def mode_translate():
    # Offline Argos Translate (CTranslate2/Marian models), no API and
    # no rate limit. Google Translate via deep-translator was tried
    # first and spammed 429 retries from the datacenter IP for 27+
    # minutes (cancelled run 49123898670), so translate locally:
    # id -> en -> vi (no direct id->vi Argos package).
    import argostranslate.package as pkg
    import argostranslate.translate as tr

    installed = {(p.from_code, p.to_code) for p in pkg.get_installed_packages()}
    for a, b in [("id", "en"), ("en", "vi")]:
        if (a, b) not in installed:
            cand = next(
                p for p in pkg.get_available_packages() if p.from_code == a and p.to_code == b
            )
            print(f"downloading argos package {a}->{b} ...", flush=True)
            pkg.install_from_path(cand.download())

    lines = load_lines("segments.txt")
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            out.append("")
            continue
        en = tr.translate(line, "id", "en")
        out.append(tr.translate(en, "en", "vi"))
        if i % 20 == 0:
            print(f"translated {i}/{len(lines)}", flush=True)
    with open("vi-segments.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"translated {len(out)} segments")


def mode_subs():
    segs = json.load(open("segments.json", encoding="utf-8"))
    vi = load_lines("vi-segments.txt")
    with open("vi.srt", "w", encoding="utf-8") as f:
        for i, s in enumerate(segs):
            txt = vi[i] if i < len(vi) else ""
            f.write(f"{i+1}\n{s['start']} --> {s['end']}\n{txt}\n\n")
    print("wrote vi.srt")


def ts_seconds(ts):
    h, m, rest = ts.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def write_silence(path, seconds, params):
    import wave

    with wave.open(path, "wb") as w:
        w.setparams(params)
        frames = b"\x00" * int(seconds * params.framerate) * params.nchannels * params.sampwidth
        w.writeframes(frames)


def mode_tts():
    import os
    import wave

    from vieneu import Vieneu

    voice = os.environ.get("TTS_VOICE") or "Trúc Ly"
    lines = [l for l in load_lines("vi-segments.txt")]
    # Original timings (if present) let us place each dubbed segment at
    # its source timestamp with silence gaps, preserving sync for the
    # whole video instead of concatenating speech back-to-back.
    segs = []
    try:
        segs = json.load(open("segments.json", encoding="utf-8"))
    except FileNotFoundError:
        pass
    tts = Vieneu(backend="onnx", mode="v3turbo", precision="int8")
    concat = []
    t_start = time.time()
    idx = 0
    prev_end = 0.0
    wav_params = None
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        audio = tts.infer(line, voice=voice)
        out = f"seg-{idx:04d}.wav"
        tts.save(audio, out)
        if wav_params is None:
            with wave.open(out, "rb") as w:
                wav_params = w.getparams()
        if segs and i < len(segs):
            start = ts_seconds(segs[i]["start"])
            gap = start - prev_end
            if gap > 0.05:
                silence = f"silence-{idx:04d}.wav"
                write_silence(silence, gap, wav_params)
                concat.append(silence)
            prev_end = ts_seconds(segs[i]["end"])
        concat.append(out)
        idx += 1
        if idx == 1 or idx % 20 == 0:
            print(f"tts {idx} segments done", flush=True)
    with open("concat.txt", "w") as f:
        for c in concat:
            f.write(f"file '{c}'\n")
    print(f"tts total: {idx} segments, wall {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    mode = sys.argv[1]
    {"parse": mode_parse, "translate": mode_translate, "subs": mode_subs, "tts": mode_tts}[mode]()
