import os
import re
import shutil
import tempfile
import datetime as dt
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import List, Tuple, Optional, Dict

from .audio_utils import (
    read_stereo,
    split_channels,
    prep_channel_to_wav,
    ensure_mono16k,
    rms_dbfs,
)
from .vad_utils import vad_segments
from .transcriber import transcribe_file, rewrite_text_french, summarize_transcript
from .formatter import merge_and_format


def _load_mono(path: str):
    y, sr = sf.read(path, always_2d=False)
    if hasattr(y, "ndim") and y.ndim > 1:
        y = y[:, 0]
    return y.astype("float32"), sr


def _slice_to_wav(y, sr, start_s: float, end_s: float, out_path: str):
    i0 = int(start_s * sr)
    i1 = int(end_s * sr)
    sf.write(out_path, y[i0:i1], sr, subtype="PCM_16")


_TEXT_REPLACEMENTS = [
    (
        re.compile(r"\b(?:sandi|sandy|sanvi|samdi|samdy|sundi|sundy)\b", re.IGNORECASE),
        "SUNDIY",
    ),
    (re.compile(r"\bsunday\b", re.IGNORECASE), "SUNDIY"),
    (re.compile(r"\bsaint[- ]?dizier\b", re.IGNORECASE), "SUNDIY"),
    (re.compile(r"\bsaint[- ]?vincent\b", re.IGNORECASE), "SUNDIY"),
    (re.compile(r"\bsaint[- ]?denis\b", re.IGNORECASE), "SUNDIY"),
    (re.compile(r"\blamas?[- ]?lu[s]?\b", re.IGNORECASE), "Lame alu"),
    (re.compile(r"\blamalis\b", re.IGNORECASE), "Lame alu"),
    (re.compile(r"\bchenaux\b", re.IGNORECASE), "chénaux"),
    (re.compile(r"\bch[êe]nots?\b", re.IGNORECASE), "chénaux"),
    (
        re.compile(r"\bp[ée]dales?\s+automatique[s]?\b", re.IGNORECASE),
        "pergola bioclimatique",
    ),
    (
        re.compile(r"\b(?:kael|kaella|kala|khaela|khaella|kella|carla)\b", re.IGNORECASE),
        "Khaella",
    ),
    (re.compile(r"\bfrance\b", re.IGNORECASE), "France"),
    (re.compile(r"\bfranck\b", re.IGNORECASE), "France"),
    (re.compile(r"\bfran(?:ç|c)ois\b", re.IGNORECASE), "France"),
    (re.compile(r"\bsociété\s+samedi\b", re.IGNORECASE), "société SUNDIY"),
    (re.compile(r"\bSamedi\b", re.IGNORECASE), "SUNDIY"),
]

_VOICEMAIL_PATTERNS = [
    re.compile(r"\bmessagerie\s+vocale\b", re.IGNORECASE),
    re.compile(r"\br[eé]pondeur(?:\s+automatique)?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:vous\s+)?[êe]tes\s+(?:sur|bien\s+sur)\s+la\s+messagerie\b", re.IGNORECASE
    ),
    re.compile(r"\blaissez(?:er)?\s+(?:nous\s+)?un\s+message\b", re.IGNORECASE),
    re.compile(
        r"\bmerci\s+de\s+laisser\s+(?:vos\s+coordonn[eé]es|un\s+message)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bn'est\s+pas\s+disponible(?:\s+pour\s+le\s+moment)?\b", re.IGNORECASE
    ),
    re.compile(
        r"\bne\s+peut\s+pas\s+(?:prendre|r[eé]pondre)\s+(?:votre\s+appel|pour\s+le\s+moment)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bveuillez\s+laisser\s+(?:un\s+message|vos\s+coordonn[eé]es)\b",
        re.IGNORECASE,
    ),
]


def _normalize_text(txt: str) -> str:
    if not txt:
        return txt
    for pattern, repl in _TEXT_REPLACEMENTS:
        txt = pattern.sub(lambda m: repl, txt)
    return txt


def _is_voicemail_transcript(text: str) -> bool:
    if not text:
        return False
    for pattern in _VOICEMAIL_PATTERNS:
        if pattern.search(text):
            return True
    return False


def _is_meaningful_text(txt: str) -> bool:
    if not txt:
        return False
    alpha_count = sum(ch.isalpha() for ch in txt)
    if alpha_count <= 1:
        return False
    return True


def _merge_segments(
    segments: List[Tuple[float, float]], max_gap_s: float
) -> List[Tuple[float, float]]:
    if not segments:
        return []
    merged = [list(segments[0])]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap_s:
            merged[-1][1] = max(prev_end, end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def _filter_segments(
    y: np.ndarray,
    sr: int,
    segments: List[Tuple[float, float]],
    min_duration_ms: float,
    min_rms_dbfs: float,
) -> List[Tuple[float, float]]:
    cleaned: List[Tuple[float, float]] = []
    for start, end in segments:
        i0 = max(0, int(round(start * sr)))
        i1 = min(len(y), int(round(end * sr)))
        if i1 <= i0:
            continue
        segment = y[i0:i1]
        duration_ms = (end - start) * 1000.0
        energy = rms_dbfs(segment)
        # Drop very weak segments, and short/quiet segments that are likely noise.
        if energy < (min_rms_dbfs - 5.0):
            continue
        if duration_ms < min_duration_ms and energy < min_rms_dbfs:
            continue
        cleaned.append((start, end))
    return cleaned


def _prepare_segments(
    y: np.ndarray,
    sr: int,
    segments: List[Tuple[float, float]],
    max_gap_s: float,
    min_duration_ms: float,
    min_rms: float,
) -> List[Tuple[float, float]]:
    if not segments:
        return []
    segments = sorted(segments, key=lambda x: x[0])
    segments = _merge_segments(segments, max_gap_s)
    return _filter_segments(y, sr, segments, min_duration_ms, min_rms)


def _check_voicemail_preview(
    mix: np.ndarray,
    sr: int,
    tmp_dir: str,
    lang: str,
    model: str,
    max_preview_s: float = 75.0,
) -> bool:
    if mix is None or sr <= 0:
        return False
    duration_s = len(mix) / float(sr) if sr else 0.0
    preview_duration = min(duration_s, max_preview_s)
    preview_samples = int(preview_duration * sr)
    if preview_samples <= 0:
        preview_samples = min(len(mix), int(sr * 10)) if sr else 0
    if preview_samples <= 0:
        return False
    tmp_mix = os.path.join(tmp_dir, "voicemail_tmp.wav")
    asr_mix = os.path.join(tmp_dir, "voicemail_asr.wav")
    prep_channel_to_wav(mix[:preview_samples], sr, tmp_mix, asr_mix)
    full_text = transcribe_file(asr_mix, lang=lang, model=model)
    full_text = _normalize_text(full_text)
    return _is_voicemail_transcript(full_text)


def is_voicemail_audio(
    in_path: str, lang: str = "fr", model: str = "gpt-4o-mini-transcribe"
) -> bool:
    data, sr = read_stereo(in_path)
    mix = data.mean(axis=1)
    with tempfile.TemporaryDirectory() as tmp_dir:
        return _check_voicemail_preview(mix, sr, tmp_dir, lang, model)


def process_stereo(
    in_path: str, outdir: str, lang: str = "fr", model: str = "gpt-4o-mini-transcribe"
) -> Optional[Dict[str, Optional[str]]]:
    base = os.path.splitext(os.path.basename(in_path))[0]
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir_path = Path(outdir).resolve()
    os.makedirs(outdir_path, exist_ok=True)
    session_dir = outdir_path / f"{base}-{ts}"
    os.makedirs(session_dir, exist_ok=True)

    try:
        data, sr = read_stereo(in_path)
        duration_s = float(len(data)) / float(sr) if sr else 0.0

        mix = data.mean(axis=1)
        if _check_voicemail_preview(mix, sr, str(session_dir), lang, model):
            return None

        left, right = split_channels(data)  # Client (gauche), Agent (droite)

        tmp_left = str(session_dir / "client_tmp.wav")
        tmp_right = str(session_dir / "agent_tmp.wav")
        out_left = str(session_dir / "client_asr.wav")
        out_right = str(session_dir / "agent_asr.wav")

        prep_channel_to_wav(left, sr, tmp_left, out_left)
        prep_channel_to_wav(right, sr, tmp_right, out_right)

        vad_left = str(session_dir / "client_vad.wav")
        vad_right = str(session_dir / "agent_vad.wav")
        ensure_mono16k(out_left, vad_left)
        ensure_mono16k(out_right, vad_right)
        yL, srL = _load_mono(vad_left)
        yR, srR = _load_mono(vad_right)
        assert srL == 16000 and srR == 16000

        segL = vad_segments(
            yL, srL, aggressiveness=2, frame_ms=30, min_seg_ms=300, pad_ms=150
        )
        segR = vad_segments(
            yR, srR, aggressiveness=2, frame_ms=30, min_seg_ms=300, pad_ms=150
        )
        segL = _prepare_segments(
            yL, srL, segL, max_gap_s=0.9, min_duration_ms=400.0, min_rms=-36.5
        )
        segR = _prepare_segments(
            yR, srR, segR, max_gap_s=0.8, min_duration_ms=350.0, min_rms=-33.0
        )

        client_items = []
        for i, (s, e) in enumerate(segL):
            seg_path = str(session_dir / f"client_{i:03d}.wav")
            _slice_to_wav(yL, srL, s, e, seg_path)
            txt = transcribe_file(seg_path, lang=lang, model=model)
            txt = _normalize_text(txt).strip()
            if not _is_meaningful_text(txt):
                continue
            client_items.append((s, e, txt))

        agent_items = []
        for i, (s, e) in enumerate(segR):
            seg_path = str(session_dir / f"agent_{i:03d}.wav")
            _slice_to_wav(yR, srR, s, e, seg_path)
            txt = transcribe_file(seg_path, lang=lang, model=model)
            txt = _normalize_text(txt).strip()
            if not _is_meaningful_text(txt):
                continue
            agent_items.append((s, e, txt))

        final_text = merge_and_format(client_items, agent_items)
        if final_text.strip():
            refined = rewrite_text_french(final_text)
            if refined.strip():
                lines = []
                for line in refined.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if not stripped.startswith("[Client]") and not stripped.startswith("[Agent]"):
                        continue
                    lines.append(_normalize_text(stripped))
                final_text = "\n".join(lines).strip() + "\n"

        if not final_text.strip() or _is_voicemail_transcript(final_text):
            return None

        summary_text = summarize_transcript(final_text)
        audio_link = str(Path(in_path).resolve())
        summary_path_obj: Optional[Path] = None

        if summary_text.strip():
            summary_name = f"{base}-summary-{ts}.txt"
            summary_path_obj = outdir_path / summary_name
            summary_payload = summary_text.strip() + "\n\nSource audio : " + audio_link + "\n"
            with open(summary_path_obj, "w", encoding="utf-8") as f:
                f.write(summary_payload)
        summary_path_str = str(summary_path_obj.resolve()) if summary_path_obj else None

        return {
            "transcript_path": None,
            "summary_path": summary_path_str,
            "path": summary_path_str,
        }
    finally:
        shutil.rmtree(session_dir, ignore_errors=True)
