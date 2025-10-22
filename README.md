# Bi-Channel Transcriber (Agent droite, Client gauche)

Transcription **bi-canal** robuste (client à gauche, agent à droite) avec **tolérance aux audios clients médiocres** :
- Pré-traitement audio (filtrage passe-haut/bas, réduction de bruit, normalisation)
- **VAD (WebRTC)** pour segmenter et ignorer les silences
- Appel **OpenAI** (`gpt-4o-mini-transcribe` par défaut, bascule vers `whisper-1` en secours)
- Fusion chronologique et format **[Client] ... / [Agent] ...**

## Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # puis mets ta clé
# (Optionnel) sudo apt-get install ffmpeg
```

## CLI
```bash
python main.py -i input_stereo.wav --lang fr --outdir transcripts --model gpt-4o-mini-transcribe
```

## Microservice (FastAPI + Uvicorn)
```bash
uvicorn server:app --host 0.0.0.0 --port 8008
```

- `POST /transcriptions?wait=true|false` (multipart avec un champ `file` **ou** `path`).  
  - `wait=true` (défaut) : attend la fin du traitement et renvoie directement les chemins.  
  - `wait=false` : répond immédiatement avec `job_id`; à requêter ensuite.
- `GET /transcriptions/{job_id}` pour suivre l’état (`processing`, `completed`, `skipped`, `failed`) et récupérer `summary_path` (alias `path`) — chemin absolu du fichier de synthèse; la transcription complète est supprimée après traitement.
- `POST /voicemail-check` (multipart avec `file` ou `path`) renvoie `{ "is_voicemail": true|false }` avant de lancer une transcription.

Exemple d’appel sans upload (en passant uniquement le chemin local déjà disponible) :
```bash
curl -X POST "http://localhost:8008/transcriptions?wait=true" \
	-F 'path=/home/iari/Documents/TelPRX/FRANCE-stereo.wav' \
	-F 'lang=fr' \
	-F 'model=gpt-4o-mini-transcribe'
```

La synthèse générée termine désormais par une ligne `Source audio : …` qui pointe vers le fichier traité.
