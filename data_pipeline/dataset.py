import numpy as np
from torch.utils.data import Dataset
import torch

class GPTDataset(Dataset):
	def __init__(self, path, context_length):
		self.ids = np.memmap(path,mode='r',dtype=np.uint16)
		self.context_length = context_length

	def __len__(self):
		return (len(self.ids)) // (self.context_length)
	
	def __getitem__(self,i):
		ids = torch.tensor(
			self.ids[i*self.context_length:((i+1)*self.context_length)+1],
			dtype=torch.long
		)
		return ids[:-1],ids[1:]
