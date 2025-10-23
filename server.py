import asyncio
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src.pipeline import is_voicemail_audio, process_stereo


@dataclass
class JobInfo:
	job_id: str
	status: str = "queued"
	result: Optional[Dict[str, Optional[str]]] = None
	error: Optional[str] = None
	event: asyncio.Event = field(default_factory=asyncio.Event)
	input_path: Optional[Path] = None
	delete_input: bool = True

	def to_dict(self) -> Dict[str, Optional[str]]:
		payload: Dict[str, Optional[str]] = {
			"job_id": self.job_id,
			"status": self.status,
		}
		if self.error:
			payload["error"] = self.error
		if self.result:
			payload.update(self.result)
		return payload


app = FastAPI(title="Bi-channel Transcriber Service")
JOBS: Dict[str, JobInfo] = {}
UPLOAD_DIR = Path("uploads")
TRANSCRIPTION_DIR = Path("transcriptions")
LEGACY_TRANSCRIPTION_DIR = Path("transcripts")

for directory in (UPLOAD_DIR, TRANSCRIPTION_DIR, LEGACY_TRANSCRIPTION_DIR):
	directory.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a"}


async def _run_transcription(job: JobInfo, lang: str, model: str):
	try:
		if not job.input_path or not job.input_path.exists():
			raise FileNotFoundError("Input audio introuvable")
		loop = asyncio.get_running_loop()
		result = await loop.run_in_executor(
			None,
			process_stereo,
			str(job.input_path),
			str(TRANSCRIPTION_DIR),
			lang,
			model,
		)
		if result is None:
			job.status = "skipped"
			job.result = {"reason": "voicemail_detected"}
		else:
			job.status = "completed"
			job.result = result
	except Exception as exc:  # pragma: no cover - best effort logging
		job.status = "failed"
		job.error = str(exc)
	finally:
		if job.delete_input and job.input_path and job.input_path.exists():
			try:
				os.remove(job.input_path)
			except OSError:
				pass
		job.event.set()


async def _create_job(file: UploadFile) -> JobInfo:
	job_id = str(uuid.uuid4())
	safe_name = Path(file.filename or f"{job_id}.wav").name
	tmp_path = UPLOAD_DIR / f"{job_id}-{safe_name}"
	contents = await file.read()
	with tmp_path.open("wb") as buffer:
		buffer.write(contents)
	job = JobInfo(job_id=job_id, input_path=tmp_path)
	JOBS[job_id] = job
	return job


def _resolve_audio_path(path_value: str) -> Path:
	resolved = Path(path_value).expanduser()
	if not resolved.is_absolute():
		resolved = (Path.cwd() / resolved).resolve()
	else:
		resolved = resolved.resolve()
	return resolved


def _parse_wait_param(wait_value: Optional[str]) -> bool:
	if wait_value is None:
		return True
	return str(wait_value).lower() not in {"false", "0", "no"}


@app.post("/transcriptions")
async def create_transcription(
	file: UploadFile = File(None),
	path: Optional[str] = Form(None),
	lang: str = Form("fr"),
	model: str = Form("gpt-4o-mini-transcribe"),
	wait: Optional[str] = None,
):
	load_dotenv()
	if not os.getenv("OPENAI_API_KEY"):
		raise HTTPException(status_code=400, detail="OPENAI_API_KEY manquante")

	if (file is None) == (path is None):
		raise HTTPException(
			status_code=400,
			detail="Spécifie un fichier ou un chemin audio (mais pas les deux).",
		)

	job: JobInfo
	if path:
		audio_path = _resolve_audio_path(path)
		if not audio_path.exists() or not audio_path.is_file():
			raise HTTPException(status_code=400, detail="Chemin audio introuvable")
		if audio_path.suffix.lower() not in ALLOWED_EXTENSIONS:
			raise HTTPException(status_code=400, detail="Format audio non pris en charge")
		job_id = str(uuid.uuid4())
		job = JobInfo(job_id=job_id, input_path=audio_path, delete_input=False)
		JOBS[job_id] = job
	else:
		if not file.filename or Path(file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
			raise HTTPException(status_code=400, detail="Format audio non pris en charge")
		job = await _create_job(file)

	job.status = "processing"

	asyncio.create_task(_run_transcription(job, lang, model))

	if _parse_wait_param(wait):
		await job.event.wait()
		return JSONResponse(job.to_dict())

	return JSONResponse({"job_id": job.job_id, "status": job.status})


def _find_transcription_file(filename: str) -> Optional[Path]:
	if not filename:
		return None
	safe_name = Path(filename).name
	if safe_name != filename:
		return None
	for base_dir in (TRANSCRIPTION_DIR, LEGACY_TRANSCRIPTION_DIR):
		candidate = base_dir / safe_name
		if candidate.exists() and candidate.is_file():
			return candidate
	return None


@app.delete("/transcriptions/{filename}")
async def delete_transcription(filename: str):
	target = _find_transcription_file(filename)
	if not target:
		raise HTTPException(status_code=404, detail="Transcription introuvable")
	try:
		target.unlink()
	except OSError as exc:
		raise HTTPException(
			status_code=500,
			detail=f"Impossible de supprimer la transcription : {exc}",
		) from exc
	return JSONResponse(
		{
			"status": "deleted",
			"filename": filename,
			"path": str(target.resolve()),
		}
	)


@app.get("/transcriptions/{job_id}")
async def get_transcription(job_id: str):
	job = JOBS.get(job_id)
	if not job:
		raise HTTPException(status_code=404, detail="Job introuvable")
	return JSONResponse(job.to_dict())


@app.post("/voicemail-check")
async def voicemail_check(
	file: UploadFile = File(None),
	path: Optional[str] = Form(None),
	lang: str = Form("fr"),
	model: str = Form("gpt-4o-mini-transcribe"),
):
	load_dotenv()
	if not os.getenv("OPENAI_API_KEY"):
		raise HTTPException(status_code=400, detail="OPENAI_API_KEY manquante")

	if (file is None) == (path is None):
		raise HTTPException(
			status_code=400,
			detail="Spécifie un fichier ou un chemin audio (mais pas les deux).",
		)

	cleanup = False
	try:
		if path:
			audio_path = _resolve_audio_path(path)
			if not audio_path.exists() or not audio_path.is_file():
				raise HTTPException(status_code=400, detail="Chemin audio introuvable")
			if audio_path.suffix.lower() not in ALLOWED_EXTENSIONS:
				raise HTTPException(status_code=400, detail="Format audio non pris en charge")
			tmp_path = audio_path
		else:
			if not file.filename or Path(file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
				raise HTTPException(status_code=400, detail="Format audio non pris en charge")
			contents = await file.read()
			if not contents:
				raise HTTPException(status_code=400, detail="Fichier audio vide")
			job_id = str(uuid.uuid4())
			suffix = Path(file.filename).suffix or ".wav"
			tmp_path = UPLOAD_DIR / f"{job_id}-voicemail{suffix}"
			with tmp_path.open("wb") as buffer:
				buffer.write(contents)
			cleanup = True

		loop = asyncio.get_running_loop()
		is_vm = await loop.run_in_executor(
			None,
			is_voicemail_audio,
			str(tmp_path),
			lang,
			model,
		)
		return JSONResponse({"is_voicemail": bool(is_vm)})
	finally:
		if cleanup:
			try:
				os.remove(tmp_path)
			except OSError:
				pass
