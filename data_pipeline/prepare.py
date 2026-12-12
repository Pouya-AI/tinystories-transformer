
import numpy as np
from pathlib import Path
from datasets import load_from_disk
import os

def make_stream(dataset):
	for split,ds in dataset.items():
		with open(f'data/binary/{split}.bin','wb') as f:
			for batch in ds.iter(batch_size=10000):
				np.concatenate(batch['ids'],dtype=np.uint16,casting='unsafe').tofile(f)


def main():

	dataset = load_from_disk('data/tokenized_dataset')
	Path('data/binary').mkdir(parents=True,exist_ok=True)
	make_stream(dataset)


if __name__ == "__main__":
	main()