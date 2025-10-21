import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from src.pipeline import process_stereo

app = Flask(__name__)

@app.route("/transcribe", methods=["POST"])
def transcribe():
	load_dotenv()
	if not os.getenv("OPENAI_API_KEY"):
		return jsonify({"error":"OPENAI_API_KEY manquante"}), 400
	if "file" not in request.files:
		return jsonify({"error":"Aucun fichier"}), 400

	f = request.files["file"]
	lang = request.form.get("lang","fr")
	model = request.form.get("model","gpt-4o-mini-transcribe")

	filename = secure_filename(f.filename or "audio.wav")
	tmpdir = "uploads"
	os.makedirs(tmpdir, exist_ok=True)
	in_path = os.path.join(tmpdir, filename)
	f.save(in_path)

	out_data = process_stereo(in_path, outdir="transcripts", lang=lang, model=model)
	if not out_data:
		return jsonify({"ok": True, "skipped": True, "reason": "voicemail_detected"})
	return jsonify({"ok": True, **out_data})

if __name__ == "__main__":
	app.run(host="0.0.0.0", port=8008)
