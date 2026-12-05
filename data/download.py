# %%
from datasets import load_dataset
# %%
dataset = load_dataset('roneneldan/TinyStories')
dataset.save_to_disk('data/raw')
# %%
