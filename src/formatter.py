from typing import List, Tuple

def merge_and_format(
	client_segments: List[Tuple[float, float, str]],
	agent_segments: List[Tuple[float, float, str]],
) -> str:
	all_items = []
	for (s,e,txt) in client_segments:
		all_items.append((s,e,"Client"," ".join((txt or "").split())))
	for (s,e,txt) in agent_segments:
		all_items.append((s,e,"Agent"," ".join((txt or "").split())))
	all_items.sort(key=lambda x: x[0])
	lines = []
	cur_who = None
	cur_start = None
	cur_end = None
	cur_txt = []
	for s,e,who,txt in all_items:
		if not txt:
			continue
		if cur_who == who and cur_end is not None and (s - cur_end) <= 0.6:
			cur_txt.append(txt)
			cur_end = e
			continue
		if cur_who is not None and cur_who != who and cur_end is not None:
			overlap = cur_end - s
			if overlap > 0:
				prev_duration = (cur_end - cur_start) if cur_start is not None else 0.0
				cur_duration = e - s
				alpha_count = sum(ch.isalpha() for ch in txt)
				# Only suppress fragments that are extremely short interjections inside a longer speech block.
				if (
					prev_duration > 0.0
					and cur_duration > 0.0
					and prev_duration >= (cur_duration * 1.8)
					and cur_duration <= 0.45
					and alpha_count <= 4
					and overlap >= min(cur_duration, prev_duration) * 0.6
				):
					continue
		if cur_txt:
			lines.append(f"[{cur_who}] {' '.join(cur_txt).strip()}")
		cur_who = who
		cur_start = s
		cur_end = e
		cur_txt = [txt]
	if cur_txt:
		lines.append(f"[{cur_who}] {' '.join(cur_txt).strip()}")
	return "\n".join(lines) + ("\n" if lines else "")
