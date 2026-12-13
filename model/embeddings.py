import torch 
import torch.nn as nn

class Embedding(nn.Module):
	def __init__(self,vocab_size,context_length,d_model):
		super().__init__()
		
		self.token_embedding = nn.Embedding(vocab_size,d_model)
		self.positional_embedding = nn.Embedding(context_length,d_model)

	def forward(self,x):
		positions = torch.arange(x.shape[1], device=x.device)

		return self.token_embedding(x) + self.positional_embedding(positions)