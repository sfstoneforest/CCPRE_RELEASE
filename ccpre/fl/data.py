"""
数据加载与划分模块
支持 MNIST, CIFAR-10 等数据集的 Non-IID 划分
"""

import os
import random
import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


@dataclass
class DataConfig:
    """数据配置"""
    dataset_name: str = "MNIST"
    data_dir: str = "./data"
    num_clients: int = 10
    alpha: float = 0.5  # Dirichlet 浓度参数
    batch_size: int = 32
    train_ratio: float = 0.8


class DatasetPartitioner:
    """
    数据集划分器
    支持 IID 和 Non-IID (Dirichlet) 划分
    """
    
    def __init__(
        self,
        dataset: Dataset,
        num_clients: int,
        alpha: float = 0.5,
        seed: int = 42
    ):
        """
        划分数据集
        
        Args:
            dataset: PyTorch 数据集
            num_clients: 客户端数量
            alpha: Dirichlet 浓度参数 (越小越 Non-IID)
            seed: 随机种子
        """
        self.dataset = dataset
        self.num_clients = num_clients
        self.alpha = alpha
        self.seed = seed
        
        self.client_indices: Dict[int, List[int]] = {}
        
        random.seed(seed)
        np.random.seed(seed)
        
        self._partition()
    
    def _partition(self):
        """执行数据划分"""
        if hasattr(self.dataset, 'targets'):
            targets = np.array(self.dataset.targets)
        elif hasattr(self.dataset, 'labels'):
            targets = np.array(self.dataset.labels)
        else:
            targets = np.array([self.dataset[i][1] for i in range(len(self.dataset))])
        
        num_classes = len(np.unique(targets))
        
        if self.alpha <= 0:
            self._partition_iid()
        else:
            self._partition_dirichlet(targets, num_classes)
    
    def _partition_iid(self):
        """IID 划分"""
        indices = list(range(len(self.dataset)))
        random.shuffle(indices)
        
        samples_per_client = len(indices) // self.num_clients
        
        for client_id in range(self.num_clients):
            start = client_id * samples_per_client
            end = start + samples_per_client if client_id < self.num_clients - 1 else len(indices)
            self.client_indices[client_id] = indices[start:end]
    
    def _partition_dirichlet(self, targets: np.ndarray, num_classes: int):
        """
        Dirichlet Non-IID 划分
        
        Args:
            targets: 标签数组
            num_classes: 类别数量
        """
        for client_id in range(self.num_clients):
            self.client_indices[client_id] = []
        
        for class_id in range(num_classes):
            class_indices = np.where(targets == class_id)[0]
            np.random.shuffle(class_indices)
            
            class_size = len(class_indices)
            proportions = np.random.dirichlet([self.alpha] * self.num_clients)
            proportions = np.maximum(proportions, 0.02)  # 每个客户端至少 2%
            proportions = proportions / proportions.sum()
            
            counts = (proportions * class_size).astype(int)
            counts[-1] = class_size - counts[:-1].sum()  # 调整最后一个确保总和正确
            counts = np.maximum(counts, 0)  # 确保非负
            
            current_idx = 0
            for client_id in range(self.num_clients):
                count = counts[client_id]
                if count > 0:
                    end_idx = min(current_idx + count, class_size)
                    self.client_indices[client_id].extend(class_indices[current_idx:end_idx].tolist())
                    current_idx = end_idx
        
        for client_id in range(self.num_clients):
            random.shuffle(self.client_indices[client_id])
    
    def get_client_dataset(self, client_id: int) -> Subset:
        """获取客户端数据集"""
        indices = self.client_indices[client_id]
        return Subset(self.dataset, indices)
    
    def get_client_data_size(self, client_id: int) -> int:
        """获取客户端数据量"""
        return len(self.client_indices[client_id])
    
    def get_statistics(self) -> Dict:
        """获取划分统计信息"""
        stats = {
            'num_clients': self.num_clients,
            'total_samples': len(self.dataset),
            'client_sizes': {},
            'alpha': self.alpha
        }
        
        for client_id in range(self.num_clients):
            stats['client_sizes'][client_id] = self.get_client_data_size(client_id)
        
        return stats


def get_dataset(name: str, data_dir: str, train: bool = True) -> Dataset:
    """
    获取数据集
    
    Args:
        name: 数据集名称 (MNIST, CIFAR10)
        data_dir: 数据目录
        train: 是否为训练集
    """
    name = name.upper()
    
    if name == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        dataset_path = os.path.join(data_dir, "MNIST")
        raw_path = os.path.join(dataset_path, "raw")
        exists = os.path.exists(raw_path) and len(os.listdir(raw_path)) > 0 if os.path.exists(raw_path) else False
        return torchvision.datasets.MNIST(
            root=data_dir,
            train=train,
            download=not exists,
            transform=transform
        )
    
    elif name == "CIFAR10":
        if train:
            transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
            ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
            ])
        
        dataset_path = os.path.join(data_dir, "cifar-10-batches-py")
        exists = os.path.exists(dataset_path) and len(os.listdir(dataset_path)) > 0 if os.path.exists(dataset_path) else False
        return torchvision.datasets.CIFAR10(
            root=data_dir,
            train=train,
            download=not exists,
            transform=transform
        )
    
    else:
        raise ValueError(f"不支持的数据集: {name}")


def get_data_loaders(
    dataset_name: str = "MNIST",
    data_dir: str = "./data",
    num_clients: int = 10,
    alpha: float = 0.5,
    batch_size: int = 32,
    seed: int = 42
) -> Tuple[List[DataLoader], DataLoader, DatasetPartitioner]:
    """
    获取数据加载器
    
    Args:
        dataset_name: 数据集名称
        data_dir: 数据目录
        num_clients: 客户端数量
        alpha: Dirichlet 参数
        batch_size: 批大小
        seed: 随机种子
    
    Returns:
        client_loaders: 客户端数据加载器列表
        test_loader: 测试数据加载器
        partitioner: 数据划分器
    """
    train_dataset = get_dataset(dataset_name, data_dir, train=True)
    test_dataset = get_dataset(dataset_name, data_dir, train=False)
    
    partitioner = DatasetPartitioner(
        dataset=train_dataset,
        num_clients=num_clients,
        alpha=alpha,
        seed=seed
    )
    
    client_loaders = []
    # Use multiple workers and pinned memory for fast GPU transfer
    nw = 2 if num_clients >= 2 else 0
    for client_id in range(num_clients):
        client_dataset = partitioner.get_client_dataset(client_id)
        loader = DataLoader(
            client_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=nw,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(nw > 0),
        )
        client_loaders.append(loader)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(nw > 0),
    )
    
    return client_loaders, test_loader, partitioner


if __name__ == "__main__":
    print("=" * 50)
    print("数据划分测试")
    print("=" * 50)
    
    client_loaders, test_loader, partitioner = get_data_loaders(
        dataset_name="MNIST",
        num_clients=5,
        alpha=0.5
    )
    
    print(f"\n客户端数量: {len(client_loaders)}")
    print(f"测试集大小: {len(test_loader.dataset)}")
    
    stats = partitioner.get_statistics()
    print(f"\n数据分布:")
    for client_id, size in stats['client_sizes'].items():
        print(f"  Client {client_id}: {size} samples")
