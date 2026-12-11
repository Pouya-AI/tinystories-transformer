from tokenizer.utils import *
import pickle
import yaml
import regex as re
from functools import lru_cache
from datasets import load_from_disk, Features, Sequence, Value, DatasetDict



@lru_cache(maxsize=100_000)

class Tokenizer():
	def __init__(self,vocab_dir='tokenizer/vocab.pkl',merges_dir='tokenizer/merges.pkl',
					cfgs_dir='configs/debug.yaml',dataset=None):	
		self.vocab = pickle.load(open(vocab_dir, 'rb'))
		self.merges = pickle.load(open(merges_dir, 'rb'))
		cfgs = yaml.safe_load(open(cfgs_dir))
		self.pattern = re.compile(cfgs['tokenizer']['re_pattern'])
	
	def encode(self,text):
		return [i for chunk in self.pattern.findall(text)
				for i in self.encode_chunk(chunk)] + [256]

	@lru_cache(maxsize=100_000)
	def encode_chunk(self, chunk):
		ids = text_to_bytes(chunk)
		merges = self.merges
		inf = float("inf")

		while len(ids) > 1:
			pair = min(zip(ids, ids[1:]),
					key=lambda p: merges.get(p, inf))

			if pair not in merges:
				break

			ids = merge_pair(ids, pair, merges[pair])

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
				batch_size=1000,
				num_proc=num_proc,
				remove_columns=ds.column_names,
				features=features
			)
			for split, ds in dataset.items()
		})

		if save:
			result.save_to_disk("data/tokenized_dataset")

		return result


