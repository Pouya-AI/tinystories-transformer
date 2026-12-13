from torch.utils.data import DataLoader, RandomSampler
from data_pipeline.dataset import GPTDataset

gptdataset = GPTDataset(path='data/binary/train.bin',context_length=256)

def get_dataloaders(context_length=256, batch_size=32,
                    load_all=False, num_samples=32000,
					replacement=True):
	loaders = {}

	for split in ['train', 'validation', 'test']:
		ds = GPTDataset(f'data/binary/{split}.bin',context_length=context_length)

		sampler = RandomSampler(
			ds, replacement=replacement, num_samples=num_samples
		) if split=='train' and not load_all else None

		loaders[split] = DataLoader(ds, batch_size=batch_size,
		                             shuffle=True if load_all and split=='train' else False,
		                             sampler = sampler,
		                             num_workers=0)

	return loaders