# transcribe_test.py
import os
from faster_whisper import WhisperModel
from pathlib import Path
import json

# === CONFIG ===
MODEL_SIZE = "large-v3-turbo"       # Good balance: accurate + fits 4GB VRAM with int8
# Alternatives: "medium.en" (faster, English-only), "large-v3" (best but heavier)
COMPUTE_TYPE = "int8_float16"       # Saves VRAM, good for RTX 3050
DEVICE = "cuda"                     # Your GPU!
BEAM_SIZE = 5                       # Higher = more accurate, slower

# Put a test video or audio file here (mp4, mkv, wav, mp3 etc.)
# Example: download a short YouTube clip or use your own
AUDIO_FILE = "test_video.mp4"       # Change this to your file path!

def main():
    if not Path(AUDIO_FILE).exists():
        print(f"File not found: {AUDIO_FILE}")
        print("Tip: Place a short video/audio file in the folder and update AUDIO_FILE above.")
        return

    print(f"Loading model: {MODEL_SIZE} on {DEVICE} ({COMPUTE_TYPE})...")
    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        cpu_threads=0,          # Auto
        num_workers=4           # Adjust if needed
    )

    print("Transcribing... (this may take a few minutes for longer files)")
    segments, info = model.transcribe(
        AUDIO_FILE,
        beam_size=BEAM_SIZE,
        word_timestamps=True,   # Key: per-word timecodes!
        language="en",          # Change if not English
        vad_filter=True         # Helps with silence
    )

    detected_lang = info.language
    print(f"Detected language: {detected_lang} (probability: {info.language_probability:.2f})")

    # Collect results
    result = {
        "language": detected_lang,
        "segments": []
    }

    for segment in segments:
        words = []
        for word in segment.words:
            words.append({
                "word": word.word,
                "start": word.start,
                "end": word.end,
                "probability": word.probability
            })
        
        result["segments"].append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text,
            "words": words
        })

    # Save to JSON
    output_file = Path(AUDIO_FILE).stem + "_transcript.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Done! Transcript saved to: {output_file}")
    print("Sample first segment:")
    print(result["segments"][0] if result["segments"] else "No segments found.")

if __name__ == "__main__":
    main()