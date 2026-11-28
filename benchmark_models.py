"""Benchmark comparing base.en and small.en on the 5 technical phrases."""
import time
import wave
import numpy as np
import comtypes.client
from faster_whisper import WhisperModel

phrases = [
    "Explain deep learning.",
    "What are neural networks?",
    "Explain convolutional neural networks.",
    "What is natural language processing?",
    "Explain machine learning algorithms.",
]

def synth(text, filename):
    voice = comtypes.client.CreateObject("SAPI.SpVoice")
    stream = comtypes.client.CreateObject("SAPI.SpFileStream")
    stream_format = comtypes.client.CreateObject("SAPI.SpAudioFormat")
    stream_format.Type = 18  # SAFT16kHz16BitMono
    stream.Format = stream_format
    stream.Open(filename, 3)  # SSFMCreateForWrite
    voice.AudioOutputStream = stream
    voice.Speak(text)
    stream.Close()

def read_wav(filename):
    with wave.open(filename, "rb") as wf:
        n_frames = wf.getnframes()
        data = wf.readframes(n_frames)
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        return samples

# Generate test wavs
audio_data = []
for i, phrase in enumerate(phrases):
    fn = f"benchmark_phrase_{i}.wav"
    synth(phrase, fn)
    samples = read_wav(fn)
    audio_data.append((phrase, samples, fn))

models_to_test = ["base.en", "small.en"]
results = {}

for model_name in models_to_test:
    print(f"\n{'='*60}\nEvaluating model: {model_name}\n{'='*60}")
    t0 = time.monotonic()
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    load_time = time.monotonic() - t0
    print(f"Model {model_name} loaded in {load_time:.2f}s")

    model_results = []
    total_time = 0.0

    for phrase, samples, fn in audio_data:
        # Test default transcribe
        t_start = time.monotonic()
        segments, info = model.transcribe(
            samples,
            language="en",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        transcribed = " ".join(s.text.strip() for s in segments).strip()
        elapsed = time.monotonic() - t_start
        total_time += elapsed

        # Normalize for simple comparison
        norm_expected = phrase.lower().rstrip(".?!")
        norm_actual = transcribed.lower().rstrip(".?!")
        exact_match = norm_expected == norm_actual

        print(f"  Target:      {phrase}")
        print(f"  Transcribed: {transcribed} ({elapsed:.3f}s) [{'MATCH' if exact_match else 'DIFF'}]")

        model_results.append({
            "target": phrase,
            "transcribed": transcribed,
            "elapsed": elapsed,
            "exact_match": exact_match,
        })

    results[model_name] = {
        "load_time": load_time,
        "total_time": total_time,
        "avg_time": total_time / len(phrases),
        "matches": sum(1 for r in model_results if r["exact_match"]),
        "details": model_results,
    }

print("\n" + "="*60)
print("SUMMARY COMPARISON:")
print("="*60)
for m, r in results.items():
    print(f"Model: {m}")
    print(f"  Matches: {r['matches']}/{len(phrases)} ({(r['matches']/len(phrases))*100:.1f}%)")
    print(f"  Avg inference latency: {r['avg_time']:.3f}s per phrase")
    print(f"  Total inference time:  {r['total_time']:.3f}s")
    print(f"  Model load time:       {r['load_time']:.2f}s")

# Cleanup benchmark wavs
import os
for i in range(len(phrases)):
    try:
        os.remove(f"benchmark_phrase_{i}.wav")
    except Exception:
        pass
try:
    os.remove("test_dl.wav")
except Exception:
    pass