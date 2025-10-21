#!/usr/bin/env python3
import os
import argparse
from dotenv import load_dotenv
from src.pipeline import process_stereo

def main():
	load_dotenv()
	parser = argparse.ArgumentParser(description="Transcription bi-canal (Client: gauche, Agent: droite)")
	parser.add_argument("-i","--input", required=True, help="Fichier stéréo (wav/mp3/m4a/...)")
	parser.add_argument("--outdir", default="transcripts", help="Dossier de sortie")
	parser.add_argument("--lang", default="fr", help="Langue (ex: fr, en)")
	parser.add_argument("--model", default="gpt-4o-mini-transcribe", help="Modèle OpenAI")
	args = parser.parse_args()

	if not os.getenv("OPENAI_API_KEY"):
		raise SystemExit("OPENAI_API_KEY manquante (dans .env ou variables d'environnement)")

	result = process_stereo(args.input, args.outdir, lang=args.lang, model=args.model)
	if not result:
		print("Audio détecté comme messagerie vocale : aucune transcription générée.")
	else:
		txt_path = result.get("transcript_path")
		summary_path = result.get("summary_path")
		if txt_path:
			print(f"Transcription écrite : {txt_path}")
		if summary_path:
			print(f"Synthèse écrite : {summary_path}")

if __name__ == "__main__":
	main()
