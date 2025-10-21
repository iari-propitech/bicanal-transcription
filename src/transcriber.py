import re
from typing import Optional
from openai import OpenAI

def transcribe_file(path: str, lang: str = "fr", model: str = "gpt-4o-mini-transcribe",
		prompt: Optional[str] = None) -> str:
	client = OpenAI()
	m = model or "gpt-4o-mini-transcribe"
	prompt_text = prompt or None
	params = {"model": m, "language": lang}
	if prompt_text:
		params["prompt"] = prompt_text
	try:
		with open(path, "rb") as f:
			resp = client.audio.transcriptions.create(
				file=f,
				**params
			)
		return getattr(resp, "text", str(resp))
	except Exception:
		fallback_params = {"model": "whisper-1", "language": lang}
		if prompt_text:
			fallback_params["prompt"] = prompt_text
		with open(path, "rb") as f:
			resp = client.audio.transcriptions.create(
				file=f,
				**fallback_params
			)
		return getattr(resp, "text", str(resp))

def rewrite_text_french(text: str, model: str = "gpt-4o-mini") -> str:
	if not text or not text.strip():
		return text
	client = OpenAI()
	system_prompt = (
		"Tu es un rédacteur français spécialisé dans la retranscription téléphonique. "
		"Nettoie les hésitations, interjections ou bruits ('euh', 'mh', '...'), et reformule en français standard. "
		"Fusionne les phrases d'un même intervenant pour obtenir des lignes complètes et naturelles, "
		"en conservant impérativement le format [Client] ... ou [Agent] ... sans jamais ajouter de ligne vide. "
		"Conserve le sens, les informations commerciales et les chiffres."
	)
	try:
		resp = client.responses.create(
			model=model or "gpt-4o-mini",
			input=[
				{"role": "system", "content": system_prompt},
				{"role": "user", "content": text}
			],
			max_output_tokens=4096,
			temperature=0.0
		)
		output = getattr(resp, "output_text", None)
		if output:
			return output.strip()
		return text
	except Exception:
		return text

def summarize_transcript(full_text: str, model: str = "gpt-4o-mini") -> str:
	if not full_text or not full_text.strip():
		return ""
	client = OpenAI()
	word_count = len(re.findall(r"\w+", full_text))
	if word_count <= 0:
		word_count = 1
	if word_count < 120:
		target_points = "3 elements principaux"
	elif word_count < 250:
		target_points = "4 a 5 elements principaux"
	elif word_count < 500:
		target_points = "6 a 8 elements principaux"
	elif word_count < 800:
		target_points = "8 a 10 elements principaux"
	else:
		target_points = "12 elements principaux ou plus si necessaire"
	system_prompt = (
		"Tu es un responsable commercial qui resume fidelement des transcriptions d'appel en francais.\n"
		"Consignes:\n"
		"- Utilise du Markdown simple.\n"
		"- Si la conversation concerne un devis, une pergola, un projet d'amenagement ou un besoin materiel detaille, produis deux sections :\n"
		"  * 'Besoins du client' avec des puces et des mots clefs importants en gras.\n"
		"  * 'Questions essentielles posees -> Reponses' en liste de puces (format Agent/Client) ou numerotee lorsque pertinent.\n"
		"- Dans les autres cas, fournis une liste numerotee des points essentiels.\n"
		"- Adapte la longueur de la synthese au volume d'information. La transcription contient "
		f"{word_count} mots : vize {target_points} et ajoute du detail uniquement si utile.\n"
		"- Reste strictement factuel, sans inventer d'informations et sans references a des fichiers audio.\n"
		"- N'ajoute ni introduction ni conclusion superflue."
	)
	try:
		resp = client.responses.create(
			model=model or "gpt-4o-mini",
			input=[
				{"role": "system", "content": system_prompt},
				{"role": "user", "content": full_text},
			],
			max_output_tokens=2048,
			temperature=0.2,
		)
		output = getattr(resp, "output_text", None)
		if output:
			return output.strip()
		return ""
	except Exception:
		return ""
