import torch
from torch.utils.data.dataset import Dataset

class Indices2Dataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        image = torch.tensor(image, dtype=torch.float)
        return image, label

    def __len__(self):
        return len(self.dataset)


def get_class_num(class_list):
    index = []
    compose = []
    for class_index, j in enumerate(class_list):
        index.append(class_index)
        compose.append(j)
    return index, compose

def show_clients_data_distribution(dataset, num_classes):
    dict_per_client = []
    for client, data in enumerate(dataset):
        nums_data = [0 for _ in range(num_classes)]
        for d in data:
            nums_data[d[1]] += 1
        dict_per_client.append(nums_data)
        print(f'{client}: {nums_data}')
    return dict_per_client
