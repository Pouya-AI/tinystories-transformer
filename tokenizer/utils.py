
from collections import Counter
import regex as re
import yaml
from tqdm.notebook import tqdm

def text_to_bytes(text):
	return list(text.encode('utf-8'))

def get_pair_counts(ids):
	return Counter(list(zip(ids[:-1],ids[1:])))

def merge_pair(ids, pair, new_id):
	result = []
	i = 0

	while i < len(ids):
		if i + 1 < len(ids) and (ids[i], ids[i+1]) == pair:
			result.append(new_id)
			i += 2
		else:
			result.append(ids[i])
			i += 1

	return result



def get_chunks(text):
	cfgs = yaml.safe_load(open('configs/debug.yaml'))
	pattern = re.compile(cfgs['tokenizer']['re_pattern'])
	with tqdm(total=len(text), desc="Finding chunks", unit="char") as pbar:
		def generate():
			for i,story in enumerate(text):
				for m in pattern.finditer(story):
					yield m.group()
				
				pbar.update(i - pbar.n)

		return Counter(generate())

