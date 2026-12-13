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
    from deep_translator import GoogleTranslator

    lines = load_lines("segments.txt")
    tr = GoogleTranslator(source="id", target="vi")
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            out.append("")
            continue
        for attempt in range(3):
            try:
                out.append(tr.translate(line))
                break
            except Exception as e:
                print(f"[{i}] retry {attempt}: {e}", flush=True)
                time.sleep(2 * (attempt + 1))
        else:
            out.append(line)
        if i % 20 == 0:
            print(f"translated {i}/{len(lines)}", flush=True)
        time.sleep(0.1)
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


def mode_tts():
    import os

    from vieneu import Vieneu

    voice = os.environ.get("TTS_VOICE") or "Trúc Ly"
    lines = [l for l in load_lines("vi-segments.txt")]
    tts = Vieneu(backend="onnx", mode="v3turbo", precision="int8")
    concat = []
    total_audio = 0.0
    t_start = time.time()
    idx = 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        audio = tts.infer(line, voice=voice)
        out = f"seg-{idx:04d}.wav"
        tts.save(audio, out)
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
