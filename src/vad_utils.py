import collections
from typing import List, Tuple
import numpy as np
import webrtcvad

def _frame_generator(audio: bytes, sample_rate: int, frame_duration_ms: int):
	n = int(sample_rate * (frame_duration_ms / 1000.0) * 2)
	offset = 0
	while offset + n <= len(audio):
		yield audio[offset:offset+n]
		offset += n

def _bytes_from_float(y: np.ndarray) -> bytes:
	y16 = np.clip(y, -1.0, 1.0)
	y16 = (y16 * 32767.0).astype(np.int16)
	return y16.tobytes()

def vad_segments(y_mono: np.ndarray, sr: int, aggressiveness: int = 2, frame_ms: int = 30,
	min_seg_ms: int = 300, pad_ms: int = 150) -> List[Tuple[float, float]]:
	assert sr == 16000, "VAD WebRTC fonctionne en 16 kHz mono"
	vad = webrtcvad.Vad(aggressiveness)
	frames = list(_frame_generator(_bytes_from_float(y_mono), sr, frame_ms))
	num_padding_frames = int(pad_ms / frame_ms)
	ring = collections.deque(maxlen=num_padding_frames)
	triggered = False
	segments = []
	seg_start = 0.0
	t = 0.0
	for frame in frames:
		is_speech = vad.is_speech(frame, sr)
		if not triggered:
			ring.append((t, is_speech))
			if sum(1 for _,sp in ring if sp) > 0.9 * ring.maxlen:
				triggered = True
				seg_start = ring[0][0]
				ring.clear()
		else:
			ring.append((t, is_speech))
			if sum(1 for _,sp in ring if not sp) > 0.9 * ring.maxlen:
				end = ring[-1][0] + (frame_ms/1000.0)
				if (end - seg_start) * 1000 >= min_seg_ms:
					segments.append((seg_start, end))
				triggered = False
				ring.clear()
		t += (frame_ms/1000.0)
	if triggered:
		end = t
		if (end - seg_start) * 1000 >= min_seg_ms:
			segments.append((seg_start, end))
	return segments
