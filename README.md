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

## Microservice simple
```bash
python server.py
# POST /transcribe avec form-data: file=@stereo.wav, lang=fr (optionnel), model=...
```
