
from collections import Counter
import regex as re
# import yaml
from tqdm.notebook import tqdm
from multiprocessing import Pool
from functools import partial

def text_to_bytes(text):
	return list(text.encode('utf-8'))

def get_pair_counts(ids):
    return Counter(zip(ids, ids[1:]))

# def merge_pair(ids, pair, new_id):
# 	result = []
# 	i = 0

# 	while i < len(ids):
# 		if i + 1 < len(ids) and (ids[i], ids[i+1]) == pair:
# 			result.append(new_id)
# 			i += 2
# 		else:
# 			result.append(ids[i])
# 			i += 1

# 	return result

def merge_pair(ids, pair, new_id):
    result = []
    a, b = pair
    i, n = 0, len(ids)

    while i < n:
        if i + 1 < n and ids[i] == a and ids[i+1] == b:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1

    return result


# def get_chunks(text,cfgs):
# 	# cfgs = yaml.safe_load(open('configs/debug.yaml'))
# 	pattern = re.compile(cfgs['tokenizer']['re_pattern'])
# 	with tqdm(total=len(text), desc="Finding chunks", unit="char") as pbar:
# 		def generate():
# 			for i,story in enumerate(text):
# 				for m in pattern.finditer(story):
# 					yield m.group()
				
# 				pbar.update(i - pbar.n)

# 		return Counter(generate())



def count_chunks(stories, pattern):
    counts = Counter()
    for story in stories:
        counts.update(pattern.findall(story))
    return counts

def get_chunks(text, cfgs, num_proc=16):
    pattern = re.compile(cfgs["tokenizer"]["re_pattern"])
    batches = (text[i:i+5000] for i in range(0, len(text), 5000))
    counts = Counter()

    with Pool(num_proc) as pool:
        for result in tqdm(pool.imap_unordered(
            partial(count_chunks, pattern=pattern), batches
        ), total=(len(text)+4999)//5000):
            counts.update(result)

    return counts


