import os
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import numpy as np
import soundfile as sf
import librosa
import noisereduce as nr

from tqdm import tqdm

# Transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import pipeline  # for chunked ASR

# Optional diarization
try:
    from pyannote.audio import Pipeline as PyannotePipeline
    _HAS_PYANNOTE = True
except Exception:
    _HAS_PYANNOTE = False


# ----------------------------
# Audio utilities
# ----------------------------
def load_or_record_audio(input_path: str | None, sr: int = 16000) -> tuple[np.ndarray, int]:
    if input_path is None:
        raise ValueError("Recording from mic not implemented yet. Provide --input.")
    y, srr = librosa.load(input_path, sr=sr, mono=True)
    return y.astype(np.float32), srr


def trim_to_first_seconds(y: np.ndarray, sr: int, seconds: int = 60) -> np.ndarray:
    max_len = int(seconds * sr)
    return y[:max_len] if len(y) > max_len else y


def preprocess_audio(y: np.ndarray, sr: int, remove_silence: bool = False, denoise: bool = False) -> np.ndarray:
    if denoise:
        y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.5)
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = y / peak
    if remove_silence:
        intervals = librosa.effects.split(y, top_db=25)
        if len(intervals) > 0:
            y = np.concatenate([y[s:e] for s, e in intervals]) if len(intervals) > 1 else y[intervals[0][0]:intervals[0][1]]
    return y.astype(np.float32)


def save_wav(y: np.ndarray, sr: int, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, sr)


# ----------------------------
# Whisper transcription (Arabic script) — CHUNKED
# ----------------------------
class WhisperDarijaASR:
    """
    Uses HF pipeline with chunking so longer audio is fully transcribed.
    """
    def __init__(self, model_name: str = "openai/whisper-small", device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._pipeline_device = 0 if device == "cuda" else -1
        print(f"ASR device: {'cuda:0' if self._pipeline_device == 0 else 'cpu'}")

        self.asr = pipeline(
            task="automatic-speech-recognition",
            model=model_name,
            device=self._pipeline_device,
        )
        # Chunking config
        self.chunk_length_s = 15
        self.stride_length_s = (5, 5)
        self.generate_kwargs = {
            "task": "transcribe",
            "language": "ar",
            "max_new_tokens": 128,
            "no_repeat_ngram_size": 3,
        }
        try:
            self.asr.model.generation_config.task = "transcribe"
            self.asr.model.generation_config.language = "ar"
        except Exception:
            pass

    @torch.inference_mode()
    def transcribe(self, y: np.ndarray, sr: int = 16000) -> str:
        result = self.asr(
            {"array": y, "sampling_rate": sr},
            chunk_length_s=self.chunk_length_s,
            stride_length_s=self.stride_length_s,
            return_timestamps=False,
            generate_kwargs=self.generate_kwargs,
        )
        return (result.get("text") or "").strip()

    @torch.inference_mode()
    def transcribe_segment(self, y: np.ndarray, sr: int, start_s: float, end_s: float) -> str:
        """
        Transcribe a specific [start_s, end_s) slice; internally still chunked.
        """
        s = max(0, int(start_s * sr))
        e = min(len(y), int(end_s * sr))
        if e <= s:
            return ""
        segment = y[s:e]
        return self.transcribe(segment, sr=sr)


# ----------------------------
# AraT5: Darija -> MSA
# ----------------------------
class DarijaToMSA:
    def __init__(self, model_name: str = "Saidtaoussi/AraT5_Darija_to_MSA", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype)

        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        self.model.to(self.device)

    @torch.inference_mode()
    def translate(self, darija_text: str, max_new_tokens: int = 128, num_beams: int = 4) -> str:
        text = (darija_text or "").strip()
        if not text:
            return ""
        enc = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
        output_ids = self.model.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            length_penalty=1.0,
            no_repeat_ngram_size=3,
        )
        return self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


# ----------------------------
# Diarization (speaker segmentation)
# ----------------------------
class Diarizer:
    """
    Wraps pyannote diarization. Requires HUGGINGFACE_TOKEN env var.
    """
    def __init__(self, model_id: str = "pyannote/speaker-diarization-3.1"):
        if not _HAS_PYANNOTE:
            raise RuntimeError("pyannote.audio not installed. `pip install pyannote.audio`")
        token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("Missing HUGGINGFACE_TOKEN env var for pyannote. Set it and retry.")
        self.pipeline = PyannotePipeline.from_pretrained(model_id, use_auth_token=token)

    def diarize_path(self, audio_path: str):
        return self.pipeline(audio_path)

    def diarize_waveform(self, y: np.ndarray, sr: int):
        # pyannote also accepts dict with torch tensor
        waveform = torch.tensor(y).unsqueeze(0)  # (1, T)
        return self.pipeline({"waveform": waveform, "sample_rate": sr})


def seconds_to_hhmmss(x: float) -> str:
    h = int(x // 3600)
    m = int((x % 3600) // 60)
    s = x - (h*3600 + m*60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:06.3f}"
    return f"{m:02d}:{s:06.3f}"


# ----------------------------
# High-level pipeline (with optional diarization)
# ----------------------------
def process_file(
    input_path: str,
    out_audio_dir: str | None,
    seconds: int,
    remove_silence: bool,
    denoise: bool,
    asr: WhisperDarijaASR,
    translator: DarijaToMSA,
    diarize: bool = False,
    diarizer: 'Diarizer | None' = None,
    label_s1: str = "JUDGE",
    label_s2: str = "THIEF",
    save_intermediate: bool = True
):
    """
    Returns:
      - darija_text_path (str) or list when diarize
      - msa_text_path (str) or list when diarize
      - saved_audio (str)
    """
    y, sr = load_or_record_audio(input_path, sr=16000)
    y = trim_to_first_seconds(y, sr, seconds=seconds)
    y = preprocess_audio(y, sr, remove_silence=remove_silence, denoise=denoise)

    saved_audio = ""
    if save_intermediate and out_audio_dir:
        saved_audio = str(Path(out_audio_dir) / (Path(input_path).stem + f"_clean{seconds}s.wav"))
        save_wav(y, sr, saved_audio)

    if not diarize:
        # Simple single-speaker flow (old behavior)
        darija_text = asr.transcribe(y, sr=sr)
        msa_text = translator.translate(darija_text)
        return darija_text, msa_text, saved_audio

    # ----- Diarized flow -----
    if diarizer is None:
        raise RuntimeError("diarize=True but no diarizer provided.")

    # Prefer using the saved path if available (pyannote likes file paths)
    diarization = diarizer.diarize_path(saved_audio if saved_audio else input_path)

    # Collect segments
    segments = []  # (start, end, spk)
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append((float(turn.start), float(turn.end), str(speaker)))
    segments.sort(key=lambda x: x[0])

    # Map speakers to two human labels by total duration
    durations = {}
    for s, e, spk in segments:
        durations[spk] = durations.get(spk, 0.0) + (e - s)
    ordered = sorted(durations.items(), key=lambda kv: kv[1], reverse=True)
    if len(ordered) == 0:
        # fallback: no segments detected
        darija_text = asr.transcribe(y, sr=sr)
        msa_text = translator.translate(darija_text)
        return darija_text, msa_text, saved_audio

    # Assign labels
    spk_to_label = {}
    if len(ordered) == 1:
        spk_to_label[ordered[0][0]] = label_s1
    else:
        spk_to_label[ordered[0][0]] = label_s1  # longest talk time -> JUDGE by default
        spk_to_label[ordered[1][0]] = label_s2  # second -> THIEF
        # extras keep generic SPEAKER_x
        for spk, _dur in ordered[2:]:
            spk_to_label[spk] = spk

    # Transcribe per segment and translate
    diarized_lines_darija = []
    diarized_lines_msa = []
    for (start, end, spk) in segments:
        label = spk_to_label.get(spk, spk)
        text_d = asr.transcribe_segment(y, sr, start, end)
        text_m = translator.translate(text_d) if text_d else ""
        ts = f"[{seconds_to_hhmmss(start)} → {seconds_to_hhmmss(end)}]"
        diarized_lines_darija.append(f"{ts} {label}: {text_d}")
        diarized_lines_msa.append(f"{ts} {label}: {text_m}")

    darija_text = "\n".join(diarized_lines_darija)
    msa_text = "\n".join(diarized_lines_msa)
    return darija_text, msa_text, saved_audio


def is_audio_file(p: Path) -> bool:
    return p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}


def main():
    parser = argparse.ArgumentParser(description="Darija Speech → MSA Text pipeline (with optional diarization)")
    parser.add_argument("--input", type=str, required=True, help="Path to an audio file OR a folder for batch processing.")
    parser.add_argument("--seconds", type=int, default=60, help="Trim to first N seconds.")
    parser.add_argument("--remove-silence", action="store_true", help="Remove long silences before ASR.")
    parser.add_argument("--denoise", action="store_true", help="Apply noise reduction before ASR (off by default).")
    parser.add_argument("--diarize", action="store_true", help="Run speaker diarization (needs HUGGINGFACE_TOKEN).")
    parser.add_argument("--label-s1", type=str, default="JUDGE", help="Label for the main speaker (longest talk time).")
    parser.add_argument("--label-s2", type=str, default="THIEF", help="Label for the second speaker.")
    parser.add_argument("--save-audio-dir", type=str, default="outputs/audio", help="Where to save cleaned clips.")
    parser.add_argument("--save-text-dir", type=str, default="outputs/text", help="Where to save transcripts/translations.")
    parser.add_argument("--whisper", type=str, default="openai/whisper-small", help="HF model id for Whisper.")
    parser.add_argument("--arat5", type=str, default="Saidtaoussi/AraT5_Darija_to_MSA", help="HF model id for AraT5.")
    args = parser.parse_args()

    Path(args.save_audio_dir).mkdir(parents=True, exist_ok=True)
    Path(args.save_text_dir).mkdir(parents=True, exist_ok=True)

    asr = WhisperDarijaASR(model_name=args.whisper)
    translator = DarijaToMSA(model_name=args.arat5)
    diarizer = None
    if args.diarize:
        if not _HAS_PYANNOTE:
            raise RuntimeError("You requested --diarize but pyannote.audio is not installed.")
        diarizer = Diarizer()

    input_path = Path(args.input)
    results = []

    if input_path.is_dir():
        files = [p for p in sorted(input_path.iterdir()) if p.is_file() and is_audio_file(p)]
        for p in tqdm(files, desc="Batch processing"):
            darija, msa, saved_audio = process_file(
                str(p), args.save_audio_dir, args.seconds, args.remove_silence, args.denoise,
                asr, translator, diarize=args.diarize, diarizer=diarizer,
                label_s1=args.label_s1, label_s2=args.label_s2
            )
            # Save texts (speaker-tagged if diarize)
            base = Path(args.save_text_dir) / p.stem
            with open(str(base) + "_darija.txt", "w", encoding="utf-8") as f:
                f.write(darija + "\n")
            with open(str(base) + "_msa.txt", "w", encoding="utf-8") as f:
                f.write(msa + "\n")
            results.append((str(p), saved_audio, str(base) + "_darija.txt", str(base) + "_msa.txt"))
    else:
        darija, msa, saved_audio = process_file(
            str(input_path), args.save_audio_dir, args.seconds, args.remove_silence, args.denoise,
            asr, translator, diarize=args.diarize, diarizer=diarizer,
            label_s1=args.label_s1, label_s2=args.label_s2
        )
        base = Path(args.save_text_dir) / input_path.stem
        darija_path = str(base) + "_darija.txt"
        msa_path = str(base) + "_msa.txt"
        with open(darija_path, "w", encoding="utf-8") as f:
            f.write(darija + "\n")
        with open(msa_path, "w", encoding="utf-8") as f:
            f.write(msa + "\n")
        results.append((str(input_path), saved_audio, darija_path, msa_path))

    # Pretty print a summary
    print("\nDone. Summary:")
    for item in results:
        in_audio, out_audio, darija_txt, msa_txt = item
        print(f"- Input: {in_audio}")
        if out_audio:
            print(f"  Cleaned/trimmed audio: {out_audio}")
        print(f"  Darija transcript: {darija_txt}")
        print(f"  MSA translation:   {msa_txt}")


if __name__ == "__main__":
    main()
