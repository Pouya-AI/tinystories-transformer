from tokenizer.utils import *
import pickle
import yaml
import regex as re
from functools import lru_cache
from datasets import load_from_disk, Features, Sequence, Value, DatasetDict
from collections import Counter, defaultdict
from tqdm.auto import tqdm


class Tokenizer():
	def __init__(self,cfgs_dir='configs/debug.yaml',dataset=None):	
		
		cfgs = yaml.safe_load(open(cfgs_dir))
		self.cfgs = cfgs
		self.pattern = re.compile(cfgs['tokenizer']['re_pattern'])
		self.dataset=dataset

	def load_stats(self,vocab_dir='tokenizer/vocab.pkl',merges_dir='tokenizer/merges.pkl'):
		self.vocab = pickle.load(open(vocab_dir, 'rb'))
		self.merges = pickle.load(open(merges_dir, 'rb'))
		self.vocab_size = len(self.vocab)
		
	def encode(self,text):
		return [i for chunk in self.pattern.findall(text)
				for i in self.encode_chunk(chunk)] + [256]

	@lru_cache(maxsize=200_000)
	def encode_chunk(self, chunk):
		ids = text_to_bytes(chunk)
		merges = self.merges
		inf = float("inf")

		while len(ids) > 1:
			pair = min(zip(ids, ids[1:]),
					key=lambda p: merges.get(p, inf))
			new_id = merges.get(pair)
			if new_id is None:
				break
			ids = merge_pair(ids, pair, new_id)

		return tuple(ids)

	def decode(self,ids):
		return b''.join(self.vocab[id] for id in ids).decode()


	def encode_dataset(self, dataset, save=False, num_proc=8):
		def process(batch):
			ids = [self.encode(text) for text in batch["text"]]
			return {"ids": ids, "num_tokens": [len(x) for x in ids]}

		features = Features({
			"ids": Sequence(Value("int16")),
			"num_tokens": Value("int32")
		})

		result = DatasetDict({
			split: ds.map(
				process,
				batched=True,
				batch_size=2000,
				num_proc=num_proc,
				remove_columns=ds.column_names,
				features=features
			)
			for split, ds in dataset.items()
		})

		if save:
			result.save_to_disk("data/tokenized_dataset")

		return result

	def train(self,dataset=None):
		if dataset:
			self.dataset = dataset
		text = dataset['train']['text']
		self.vocab_size = self.cfgs['tokenizer']['vocab_size']

		merges = {}
		vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
		vocab[256] = '<|endoftext|>'.encode()
		new_id = 257


		chunks = get_chunks(text,self.cfgs)
		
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
		pbar = tqdm(total=self.vocab_size - new_id, desc="Training BPE")
		while new_id < self.vocab_size and counts:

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

		self.vocab = vocab
		self.merges = merges
	
	def save(self,vocab_dir="tokenizer/vocab.pkl",merges_dir="tokenizer/merges.pkl"):
		with open(vocab_dir,'wb') as f:
			pickle.dump(self.vocab,f)
		with open(merges_dir,'wb') as f:
			pickle.dump(self.merges,f)
		print('vocab and merges saved')