"""
模型定义
支持 CNN 和 MLP 模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MLP(nn.Module):
    """多层感知机"""
    
    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: list = [256, 128],
        output_dim: int = 10,
        dropout: float = 0.2
    ):
        super(MLP, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)


class CNN(nn.Module):
    """卷积神经网络"""
    
    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 10,
        hidden_dim: int = 64
    ):
        super(CNN, self).__init__()
        
        self.conv1 = nn.Conv2d(input_channels, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden_dim * 2, hidden_dim * 4, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        
        self._to_linear = None
        self._compute_linear_size(input_channels)
        
        self.fc1 = nn.Linear(self._to_linear, 256)
        self.fc2 = nn.Linear(256, num_classes)
    
    def _compute_linear_size(self, input_channels: int):
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, 28, 28)
            dummy = self._forward_conv(dummy)
            self._to_linear = dummy.view(1, -1).size(1)
    
    def _forward_conv(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        return x
    
    def forward(self, x):
        x = self._forward_conv(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class CIFAR10CNN(nn.Module):
    """适用于 CIFAR-10 的 CNN"""
    
    def __init__(self, num_classes: int = 10):
        super(CIFAR10CNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def get_model(
    model_name: str,
    dataset_name: str = "MNIST",
    device: str = "cpu"
) -> nn.Module:
    """
    获取模型
    
    Args:
        model_name: 模型名称 (MLP, CNN)
        dataset_name: 数据集名称
        device: 设备
    
    Returns:
        PyTorch 模型
    """
    model_name = model_name.upper()
    dataset_name = dataset_name.upper()
    
    if dataset_name == "MNIST":
        if model_name == "MLP":
            model = MLP(input_dim=784, output_dim=10)
        elif model_name == "CNN":
            model = CNN(input_channels=1, num_classes=10)
        else:
            raise ValueError(f"不支持的模型: {model_name}")
    
    elif dataset_name == "CIFAR10":
        if model_name == "CNN":
            model = CIFAR10CNN(num_classes=10)
        elif model_name == "MLP":
            model = MLP(input_dim=3072, output_dim=10)
        else:
            raise ValueError(f"不支持的模型: {model_name}")
    
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_gradients(model: nn.Module) -> dict:
    """获取模型梯度"""
    gradients = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            gradients[name] = param.grad.clone().detach()
    return gradients


def set_model_gradients(model: nn.Module, gradients: dict):
    """设置模型梯度"""
    for name, param in model.named_parameters():
        if name in gradients:
            if param.grad is None:
                param.grad = gradients[name].clone()
            else:
                param.grad.copy_(gradients[name])


def get_model_weights(model: nn.Module) -> dict:
    """获取模型权重（包括参数和缓冲区）"""
    weights = {}
    for name, param in model.named_parameters():
        weights[name] = param.data.clone().detach().cpu()
    for name, buffer in model.named_buffers():
        weights[name] = buffer.data.clone().detach().cpu()
    return weights


def set_model_weights(model: nn.Module, weights: dict, device: str = None):
    """设置模型权重（包括参数和缓冲区）"""
    if device is None:
        device = next(model.parameters()).device
    for name, param in model.named_parameters():
        if name in weights:
            param.data.copy_(weights[name].to(device))
    for name, buffer in model.named_buffers():
        if name in weights:
            buffer.data.copy_(weights[name].to(device))


def compute_gradient_norm(model: nn.Module, norm_type: float = 2.0) -> float:
    """计算梯度范数"""
    total_norm = 0.0
    for param in model.parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
    
    return total_norm ** (1.0 / norm_type)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    
    print("=" * 50)
    print("模型测试")
    print("=" * 50)
    
    model = get_model("CNN", "MNIST", device)
    print(f"\n模型: CNN for MNIST")
    print(f"参数数量: {count_parameters(model):,}")
    
    dummy_input = torch.randn(4, 1, 28, 28).to(device)
    output = model(dummy_input)
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    print("\n" + "=" * 50)
