from torch.utils.data import Subset
import torch

def sub_dataset(dataset, length=10):
    indices = torch.randperm(len(dataset))[:length].tolist()
    dataset = Subset(dataset, indices)
    return dataset
