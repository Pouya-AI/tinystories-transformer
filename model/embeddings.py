import torch 
import torch.nn as nn

class Embedding(nn.Module):
	def __init__(self,vocab_size=8000,context_length=256,d_model=128,dropout_value=0.1):
		super().__init__()
		
		self.token_embedding = nn.Embedding(vocab_size,d_model)
		self.positional_embedding = nn.Embedding(context_length,d_model)
		self.dropout = nn.Dropout(dropout_value)

	def forward(self,x):
		positions = torch.arange(x.shape[1], device=x.device)

		return self.dropout(self.token_embedding(x) + self.positional_embedding(positions))