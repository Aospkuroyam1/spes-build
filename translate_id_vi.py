"""Translate an SRT (Indonesian) to Vietnamese using the OpenAI-compatible
API configured in ~/.config/dub.env on lavender. Keys never leave that
machine: this script reads the env file itself and prints no secrets.

Usage: python3 translate_id_vi.py in.srt out-segments.txt out.srt
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request


def load_dub_env():
    path = os.path.expanduser("~/.config/dub.env")
    env = {}
    try:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip("'\"")
    except FileNotFoundError:
        pass
    return env


def parse_srt(path):
    text = open(path, encoding="utf-8").read()
    segs = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [l for l in block.strip().splitlines() if l.strip()]
        if len(lines) < 2:
            continue
        m = re.match(r"(\d\d:\d\d:\d\d[,.]\d+)\s+-->\s+(\d\d:\d\d:\d\d[,.]\d+)", lines[1])
        if m:
            segs.append((m.group(1), m.group(2), " ".join(lines[2:])))
    return segs


def call_api(base, key, model, batch):
    prompt = (
        "Translate every string in this JSON array from Indonesian to Vietnamese.\n"
        "Keep numbers, tickers, currency codes, names and technical terms unchanged.\n"
        "Return ONLY a JSON array of translated strings, same length and order.\n\n"
        + json.dumps(batch, ensure_ascii=False)
    )
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a translation engine. Output JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 4096,
    }
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "authorization": "Bearer " + key},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        j = json.loads(r.read().decode())
    content = j["choices"][0]["message"]["content"].strip()
    m = re.search(r"\[.*\]", content, re.S)
    arr = json.loads(m.group(0))
    if len(arr) != len(batch):
        raise ValueError(f"length mismatch {len(arr)} != {len(batch)}")
    return arr


def translate_batch(base, key, model, batch):
    for attempt in range(4):
        try:
            return call_api(base, key, model, batch)
        except Exception as e:
            print(f"batch retry {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(2 * (attempt + 1))
    # fallback: one by one
    out = []
    for s in batch:
        try:
            out.append(call_api(base, key, model, [s])[0])
        except Exception as e:
            print(f"single fallback failed: {e}", flush=True)
            out.append(s)
    return out


def main():
    src, seg_out, srt_out = sys.argv[1], sys.argv[2], sys.argv[3]
    env = load_dub_env()
    base = (env.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_BASE_URL", "")).rstrip("/")
    key = env.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    model = env.get("OPENAI_MODEL") or os.environ.get("OPENAI_MODEL", "deepseek-chat")
    print(f"base={base} model={model} keylen={len(key)}")
    segs = parse_srt(src)
    print(f"segments: {len(segs)}")
    vi = []
    B = 15
    for i in range(0, len(segs), B):
        batch = [s[2] for s in segs[i : i + B]]
        vi.extend(translate_batch(base, key, model, batch))
        print(f"done {min(i + B, len(segs))}/{len(segs)}", flush=True)
    with open(seg_out, "w", encoding="utf-8") as f:
        for t in vi:
            f.write(t.replace("\n", " ") + "\n")
    with open(srt_out, "w", encoding="utf-8") as f:
        for i, ((a, b, _), t) in enumerate(zip(segs, vi)):
            f.write(f"{i+1}\n{a} --> {b}\n{t}\n\n")
    print("wrote", seg_out, srt_out)


if __name__ == "__main__":
    main()
