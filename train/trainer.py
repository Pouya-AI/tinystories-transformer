import torch
import torch.nn.functional as F
import yaml
from tqdm.notebook import tqdm
from data_pipeline.dataloader import get_dataloaders
from model.gpt import GPT


cfgs = yaml.safe_load(open('configs/debug.yaml'))
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(device)

train_loader, val_loader, test_loader = get_dataloaders().values()
model = GPT().to(device)
lr = cfgs['model']['lr']
optimizer = torch.optim.AdamW(model.parameters(),lr=lr)

model.train()

for i,(x,y) in enumerate(tqdm(val_loader)):
	x, y = x.to(device), y.to(device)

	optimizer.zero_grad(set_to_none=True)

	logits = model(x)
	loss = F.cross_entropy(
		logits.flatten(0,1),
		y.flatten()
	)

	if i%10 == 0:
		print(loss.item())
		
	loss.backward()
	torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
	optimizer.step()