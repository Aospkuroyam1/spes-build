"""VieNeu-TTS playground demo.

Env inputs:
  TTS_TEXT       text to synthesize (required-ish, has a default)
  TTS_VOICE      preset voice name; empty = default voice only
  TTS_MODE       v3turbo (default) | v3nano
  TTS_PRECISION  fp32 (default) | int8 (needs AVX512-VNNI, turbo only)

Outputs: output.wav (+ output-<voice>.wav when TTS_VOICE is set),
and prints load/infer timings + RTF for each.
"""

import os
import time
import wave

from vieneu import Vieneu

DEFAULT_TEXT = (
    "[cười] Trời ơi, cái giọng nó tự nhiên mà nó mượt mà dã man, "
    "nghe không khác gì người thật luôn. Giờ thì tha hồ mà quẩy content "
    "với cả kho giọng nói đa dạng, đủ mọi sắc thái biểu cảm. "
    "Mọi người bật loa lên rồi cùng trải nghiệm thử với mình nhé!"
)


def wav_duration(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate(), w.getframerate()


def main():
    text = os.environ.get("TTS_TEXT") or DEFAULT_TEXT
    voice = (os.environ.get("TTS_VOICE") or "").strip() or None
    mode = os.environ.get("TTS_MODE") or "v3turbo"
    precision = os.environ.get("TTS_PRECISION") or "fp32"

    print(f"mode={mode} precision={precision} voice={voice!r}")
    t0 = time.time()
    tts = Vieneu(backend="onnx", mode=mode, precision=precision)
    print(f"model load: {time.time() - t0:.2f}s")

    try:
        voices = tts.list_preset_voices()
        print(f"preset voices ({len(voices)}):")
        for label, voice_id in voices:
            print(f"  - {label} ({voice_id})")
    except Exception as e:  # listing is best-effort diagnostics
        print(f"(voice list unavailable: {e})")

    jobs = [(None, "output.wav")]
    if voice:
        jobs.append((voice, "output-voice.wav"))

    for v, out in jobs:
        t0 = time.time()
        audio = tts.infer(text, voice=v) if v else tts.infer(text)
        elapsed = time.time() - t0
        tts.save(audio, out)
        dur, rate = wav_duration(out)
        print(f"saved {out}: {dur:.2f}s @ {rate} Hz, infer {elapsed:.2f}s, RTF {elapsed / dur:.3f}")


if __name__ == "__main__":
    main()
