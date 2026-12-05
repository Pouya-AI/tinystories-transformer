import random
import numpy as np

def random_samples(dataset,n_samples=3,label='train'):
	len_dataset = len(dataset[label])
	idataset = random.sample(range(len_dataset),n_samples)
	return dataset['train'][idataset]


def drop_empties(dataset):
	
	empties = {'train':[], 'validation':[]}
	
	for key in empties.keys():
		dataset_temp = dataset[key]
		for i in range(len(dataset_temp)):
			if len(dataset_temp[i]['text'].split()) == 0:
				empties[key].append(i)
		dataset[key] = dataset_temp.select([i for i in range(len(dataset_temp)) if i not in empties[key]])
	
	return dataset


def word_count(dataset):
	for key in dataset.keys():
		if 'num_words' in dataset[key].column_names:
			print(f'num_words already exist in dataset {key}')
		else:
			dataset[key] = dataset[key].add_column('num_words',[len(sample.split()) for sample in dataset[key]['text']])
	return dataset

def describe_dist(a, save=False):
    a = np.asarray(a)
    s = {"min": a.min(), "5th": np.percentile(a, 5, method="higher"), "median": np.median(a),
         "95th": np.percentile(a, 95, method="higher"), "max": a.max()}
    if save:
        open("data/stats.txt", "w").write("\n".join(f"{k}: {v}" for k, v in s.items()))
    return s