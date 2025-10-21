import os
import shutil
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt
from typing import Tuple

def has_ffmpeg() -> bool:
	return shutil.which("ffmpeg") is not None

def read_stereo(path: str) -> Tuple[np.ndarray, int]:
	data, sr = sf.read(path, always_2d=True)
	if data.shape[1] == 1:
		data = np.concatenate([data, data], axis=1)
	return data.astype(np.float32), sr

def write_wav(path: str, y: np.ndarray, sr: int):
	sf.write(path, y, sr, subtype="PCM_16")

def split_channels(stereo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
	return stereo[:,0].copy(), stereo[:,1].copy()

def rms_dbfs(x: np.ndarray) -> float:
	rms = np.sqrt(np.mean(np.square(x)))
	rms = max(float(rms), 1e-12)
	return 20.0 * np.log10(rms)

def apply_gain_db(x: np.ndarray, gain_db: float) -> np.ndarray:
	g = 10.0 ** (gain_db / 20.0)
	return np.clip(x * g, -1.0, 1.0)

def butter_hp_lp(x: np.ndarray, sr: int, hp=100.0, lp=7500.0) -> np.ndarray:
	y = x
	if hp is not None and hp > 0:
		sos = butter(2, hp / (sr/2.0), btype='highpass', output='sos')
		y = sosfilt(sos, y)
	if lp is not None and lp > 0 and lp < (sr/2.0 - 100):
		sos = butter(4, lp / (sr/2.0), btype='lowpass', output='sos')
		y = sosfilt(sos, y)
	return y

def ffmpeg_denoise(in_path: str, out_path: str):
	cmd = [
		"ffmpeg","-y","-i", in_path,
		"-af","highpass=f=100, lowpass=f=7500, afftdn=nr=20:nf=-25:tn=1, dynaudnorm=f=200:p=0.9",
		"-ar","16000","-ac","1","-sample_fmt","s16",
		out_path
	]
	subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def python_denoise_and_norm(x: np.ndarray, sr: int) -> Tuple[np.ndarray, int]:
	y = butter_hp_lp(x, sr, hp=100.0, lp=7500.0)
	target_rms_dbfs = -24.0
	cur = rms_dbfs(y)
	gain = target_rms_dbfs - cur
	y = apply_gain_db(y, gain)
	y = np.clip(y, -0.97, 0.97)
	return y, sr

def prep_channel_to_wav(x: np.ndarray, sr: int, tmp_mono: str, out_asr: str):
	sf.write(tmp_mono, x, sr)
	if has_ffmpeg():
		ffmpeg_denoise(tmp_mono, out_asr)
	else:
		y, sr2 = python_denoise_and_norm(x, sr)
		write_wav(out_asr, y, sr2)

def ensure_mono16k(in_path: str, out_path: str):
	if has_ffmpeg():
		cmd = ["ffmpeg","-y","-i", in_path, "-ar","16000","-ac","1","-sample_fmt","s16", out_path]
		subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	else:
		y, sr = sf.read(in_path, always_2d=False)
		if hasattr(y, "ndim") and y.ndim > 1:
			y = y[:,0]
		write_wav(out_path, y, sr)
