import numpy as np
from tqdm.auto import tqdm
from functools import lru_cache
import yaml
import regex as re
import pickle
from datasets import load_from_disk

cfgs = yaml.safe_load(open('configs/debug.yaml'))
pattern = re.compile(cfgs['tokenizer']['re_pattern'])
dataset = load_from_disk('data/processed')
vocab = pickle.load(open('tokenizer/vocab.pkl', 'rb'))
merges = pickle.load(open('tokenizer/merges.pkl', 'rb'))

def text_to_bytes(text):
	return list(text.encode('utf-8'))

def merge_pair(tokens, pair, new_id):
	text = " ".join(map(str, tokens))
	pattern = rf"(?<!\S){pair[0]} {pair[1]}(?!\S)"
	return list(map(int, re.sub(pattern, str(new_id), text).split()))





@lru_cache(maxsize=100_000)
def encode_chunk(chunk):
    ids = text_to_bytes(chunk)
    while len(ids) > 1:
        pair = min(zip(ids, ids[1:]),
                   key=lambda p: merges.get(p, float('inf')))
        if pair not in merges:
            break
        ids = merge_pair(ids, pair, merges[pair])
    return tuple(ids)

def encode(text):
    return [i for chunk in pattern.findall(text)
            for i in encode_chunk(chunk)] + [256]

def main(save=True):
	if save == True:
		for split in dataset.keys():
			with open(f'data/{split}.bin','wb') as f:
				for text in tqdm(dataset[split]['text'],desc=f'{split}'):
					ids = encode(text)
					np.array(ids, dtype=np.uint16).tofile(f)


if __name__ == "__main__":
	main()