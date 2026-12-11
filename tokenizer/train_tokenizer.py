#%%
from datasets import load_from_disk
import numpy as np
from collections import Counter, defaultdict
# import re
import regex as re
from IPython.display import clear_output
import time
import yaml
import pickle
from tqdm.auto import tqdm


# %%
def text_to_bytes(text):
	return list(text.encode('utf-8'))

def get_pair_counts(ids):
	return Counter(list(zip(ids[:-1],ids[1:])))

# def get_chunks(text):
# 	pattern = re.compile(
# 		r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
# 		)
# 	with tqdm(total=len(text), desc="Finding chunks", unit="char") as pbar:
# 		def generate():
# 			for i, m in enumerate(pattern.finditer(text)):
# 				if i % 1_000_000 == 0:
# 					pbar.update(m.end() - pbar.n)
# 				yield m.group()

# 			pbar.update(len(text) - pbar.n)

# 		return Counter(generate())


def get_chunks(text,cfgs):
	# pattern = re.compile(
	# 	r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
	# 	)

	pattern = re.compile(
			cfgs['tokenizer']['re_pattern']
			)
	
	with tqdm(total=len(text), desc="Finding chunks", unit="char") as pbar:
		def generate():
			for i,story in enumerate(text):
				for m in pattern.finditer(story):
					yield m.group()
				
				pbar.update(i - pbar.n)

		return Counter(generate())

def merge_pair(tokens, pair, new_id):
    text = " ".join(map(str, tokens))
    pattern = rf"(?<!\S){pair[0]} {pair[1]}(?!\S)"
    return list(map(int, re.sub(pattern, str(new_id), text).split()))
# %% train slow
def train_slow(text,vocab_size=80000):

	merges = {}
	vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
	vocab[256] = '<|endoftext|>'.encode()
	new_id = 257

	# text = dataset['train'][0]['text']
	chunks = Counter(re.findall(r" ?\S+|\s+", text))
	chunk_count = Counter({
		tuple(text_to_bytes(word)): freq
		for word,freq in chunks.items()
	})
	
	while new_id < vcoab_size:
		# if new_id%100 == 0:
			# print(new_id)
		counts = Counter()
		for tokens,freq in chunk_count.items():
		
			for pair,count in get_pair_counts(tokens).items():
				counts[pair] += count * freq
	
		if not counts:
			break
			
		pair,_ = counts.most_common(1)[0]
		
		vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
		merges[pair] = new_id
		
		new_chunck_count = Counter()
		for tokens,freq in chunk_count.items():
			if pair[0] in tokens and pair[1] in tokens:
				merged = tuple(merge_pair(tokens,pair,new_id))
			else:
				merged = tokens
			new_chunck_count[merged] += freq
		
		new_id += 1
		chunk_count = new_chunck_count
	
	return vocab, merges

# %% train fast
def train_fast(text,vocab_size):
	
	merges = {}
	vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
	vocab[256] = '<|endoftoken|>'.encode()
	new_id = 257
	
	# text = dataset['train'][0]['text']
	# text = 'hello hello hello world world'
	chunks = Counter(re.findall(r" ?\S+|\s+", text))
	chunk_count = Counter({
		tuple(text_to_bytes(word)): freq
		for word,freq in chunks.items()
	})


	counts = Counter()

	for tokens,freq in chunk_count.items():
		for pair,count in get_pair_counts(tokens).items():
			counts[pair] += count * freq

	while new_id < vocab_size and counts:
	
		pair,_ = counts.most_common(1)[0]

		# if counts[pair] <= 0:
		#     break
		
		vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
		merges[pair] = new_id
		
		new_chunck_count = Counter()
		
		for tokens,freq in chunk_count.items():

			
			if pair[0] in tokens and pair[1] in tokens:
				merged = tuple(merge_pair(tokens,pair,new_id))
	
				for p, c in get_pair_counts(tokens).items():
					counts[p] -= c*freq

					if counts[p] == 0:
						del counts[p]
	
				for p, c in get_pair_counts(merged).items():
					counts[p] += c*freq

			else:
				merged = tokens



					
			
			new_chunck_count[merged] += freq
		
		new_id += 1
		chunk_count = new_chunck_count
	
	return vocab,merges
# %% train fast pro
def train_fast_pro(text,cfgs):
	
	vocab_size = cfgs['tokenizer']['vocab_size']
	
	print('initialising training',flush=True)
	
	merges = {}
	vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
	vocab[256] = '<|endoftext|>'.encode()
	new_id = 257

	# print('find chunks',flush=True)
	# chunks = Counter()
	# with tqdm(total=len(text), desc="Finding chunks", unit="char") as pbar:
	# 	for m in re.finditer(r" ?\S+|\s+", text):
	# 		chunks[m.group()] += 1
	# 		pbar.update(len(m.group()))

	# t0 = time.time()
	# chunks = Counter(
	# 	m.group() for m in re.finditer(r" ?\S+|\s+", text)
	# )
	# t1 = time.time()
	# print(f'Finding chunks time: {t1-t0}')
	
	chunks = get_chunks(text,cfgs)
	
	chunk_count = Counter({
		tuple(text_to_bytes(word)): freq
		for word,freq in chunks.items()
	})


	counts = Counter()
	
	pair_to_chunks: dict[tuple[int,int],set] = defaultdict(set)
	# print('make counts',flush=True)
	pbar = tqdm(total=len(chunk_count), desc="Counting pairs")
	for tokens,freq in chunk_count.items():
		for pair,count in get_pair_counts(tokens).items():
			counts[pair] += count * freq
			pair_to_chunks[pair].add(tokens)
		pbar.update(1)
	pbar.close()
	
	print('training',flush=True)
	pbar = tqdm(total=vocab_size - new_id, desc="Training BPE")
	while new_id < vocab_size and counts:

		pair,_ = counts.most_common(1)[0]
		vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
		merges[pair] = new_id

		chunks_with_pair = pair_to_chunks[pair].copy()
		
		for tokens in chunks_with_pair:
			freq = chunk_count[tokens]
			merged = tuple(merge_pair(tokens,pair,new_id))
			for p,c in get_pair_counts(tokens).items():
				counts[p] -= c*freq
				if counts[p] == 0:
					del counts[p]
				pair_to_chunks[p].remove(tokens)
				if not pair_to_chunks[p]:
					del pair_to_chunks[p]
	
			for p,c in get_pair_counts(merged).items():
				counts[p] += c*freq
				pair_to_chunks[p].add(merged)
		
			del chunk_count[tokens]
			chunk_count[merged] += freq
		
		
		new_id += 1
		pbar.update(1)
		# if new_id % 100 == 0:
		#     clear_output(wait=True)
		#     progress = 100 * (new_id - 257) / (vocab_size - 257)
		#     print(f"Training: {progress:.2f}%", flush=True)
	pbar.close()
	return vocab, merges
#%%
def main():
	configs = yaml.safe_load(open('configs/debug.yaml'))
	dataset = load_from_disk('data/processed/')
	# text = ' '.join(dataset['train']['text'])
	vocab, merges = train_fast_pro(dataset['train']['text'],configs)
	
	with open("tokenizer/vocab.pkl",'wb') as f:
		pickle.dump(vocab,f)
	with open("tokenizer/merges.pkl",'wb') as f:
		pickle.dump(merges,f)
	print('vocab and merges saved')

# %%
if __name__ == '__main__':
    main()