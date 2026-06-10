"""
投毒攻击模块
实现标签翻转攻击、梯度投毒等攻击方法
"""

import random
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


@dataclass
class AttackConfig:
    """攻击配置"""
    attack_type: str = "label_flip"
    num_malicious: int = 2
    poison_ratio: float = 1.0
    target_class: Optional[int] = None
    flip_to: Optional[int] = None
    noise_scale: float = 0.1
    attack_rounds: Optional[List[int]] = None


class PoisonedDataset(Dataset):
    """
    投毒数据集包装器
    对原始数据集进行标签翻转
    """

    def __init__(
        self,
        dataset: Dataset,
        poison_ratio: float = 1.0,
        num_classes: int = 10,
        target_class: Optional[int] = None,
        flip_to: Optional[int] = None,
        seed: int = 42
    ):
        self.dataset = dataset
        self.poison_ratio = poison_ratio
        self.num_classes = num_classes
        self.target_class = target_class
        self.flip_to = flip_to
        self.seed = seed

        rng = random.Random(seed)
        n = len(dataset)
        self.poison_indices = set(rng.sample(range(n), int(n * poison_ratio)))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data, label = self.dataset[idx]

        if idx in self.poison_indices:
            label = self._flip_label(label)

        return data, label

    def _flip_label(self, label: int) -> int:
        if self.target_class is not None and self.flip_to is not None:
            if label == self.target_class:
                return self.flip_to
            return label
        return 9 - label


class GradientPoisoner:
    """
    梯度投毒器
    对模型梯度添加噪声或缩放
    """

    def __init__(self, noise_scale: float = 0.1, scale_factor: float = 5.0):
        self.noise_scale = noise_scale
        self.scale_factor = scale_factor

    def poison_gradients(
        self,
        model: torch.nn.Module,
        method: str = "noise"
    ):
        if method == "noise":
            self._add_noise(model)
        elif method == "scale":
            self._scale_gradients(model)
        elif method == "random":
            self._randomize_gradients(model)

    def _add_noise(self, model: torch.nn.Module):
        for param in model.parameters():
            if param.grad is not None:
                noise = torch.randn_like(param.grad) * self.noise_scale
                param.grad.add_(noise)

    def _scale_gradients(self, model: torch.nn.Module):
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(self.scale_factor)

    def _randomize_gradients(self, model: torch.nn.Module):
        for param in model.parameters():
            if param.grad is not None:
                param.grad.normal_(0, param.grad.std().item() * 2)


def create_poisoned_loaders(
    client_loaders: List[torch.utils.data.DataLoader],
    num_malicious: int,
    poison_ratio: float = 1.0,
    num_classes: int = 10,
    target_class: Optional[int] = None,
    flip_to: Optional[int] = None,
    seed: int = 42
) -> Tuple[List[torch.utils.data.DataLoader], List[int]]:
    """
    创建包含投毒客户端的数据加载器

    Args:
        client_loaders: 原始客户端数据加载器
        num_malicious: 恶意客户端数量
        poison_ratio: 投毒比例
        num_classes: 类别数量
        target_class: 目标类别
        flip_to: 翻转到哪个类别
        seed: 随机种子

    Returns:
        poisoned_loaders: 包含投毒的数据加载器
        malicious_ids: 恶意客户端 ID 列表
    """
    from torch.utils.data import DataLoader

    num_clients = len(client_loaders)
    rng = random.Random(seed)
    malicious_ids = rng.sample(range(num_clients), min(num_malicious, num_clients))

    poisoned_loaders = []
    for i, loader in enumerate(client_loaders):
        if i in malicious_ids:
            dataset = loader.dataset
            poisoned_dataset = PoisonedDataset(
                dataset=dataset,
                poison_ratio=poison_ratio,
                num_classes=num_classes,
                target_class=target_class,
                flip_to=flip_to,
                seed=seed + i
            )
            new_loader = DataLoader(
                poisoned_dataset,
                batch_size=loader.batch_size,
                shuffle=True,
                num_workers=0
            )
            poisoned_loaders.append(new_loader)
        else:
            poisoned_loaders.append(loader)

    return poisoned_loaders, malicious_ids


def get_attack_summary(
    attack_config: AttackConfig,
    malicious_ids: List[int]
) -> Dict:
    """获取攻击摘要"""
    return {
        'attack_type': attack_config.attack_type,
        'num_malicious': attack_config.num_malicious,
        'poison_ratio': attack_config.poison_ratio,
        'target_class': attack_config.target_class,
        'flip_to': attack_config.flip_to,
        'malicious_ids': malicious_ids
    }
