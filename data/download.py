# %%
from datasets import load_dataset
# %%
ds = load_dataset('roneneldan/TinyStories')
print(ds)
# %%

ds
# %%

for i in range(3):
    print(ds['train'][i]['text'],'\n---')
# %%
print(ds['train'][0]['text'])
# %%

