"""
联邦学习客户端
"""

import time
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer

from .models import get_model_weights, set_model_weights, compute_gradient_norm


@dataclass
class ClientConfig:
    """客户端配置"""
    client_id: int
    local_epochs: int = 5
    learning_rate: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class TrainResult:
    """训练结果"""
    client_id: int
    num_samples: int
    local_epochs: int
    loss: float
    accuracy: float
    gradient_norm: float
    train_time: float
    model_weights: Dict[str, torch.Tensor]


class FLClient:
    """
    联邦学习客户端
    """
    
    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        config: Optional[ClientConfig] = None
    ):
        """
        初始化客户端
        
        Args:
            client_id: 客户端 ID
            model: 本地模型
            train_loader: 训练数据加载器
            config: 客户端配置
        """
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.config = config or ClientConfig(client_id=client_id)
        
        self.device = self.config.device
        self.model.to(self.device)
        
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.config.learning_rate,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        self.train_loss_history = []
        self.train_acc_history = []
    
    def set_global_weights(self, global_weights: Dict[str, torch.Tensor]):
        """设置全局模型权重"""
        set_model_weights(self.model, global_weights, self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.config.learning_rate,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay
        )
    
    def get_local_weights(self) -> Dict[str, torch.Tensor]:
        """获取本地模型权重"""
        return get_model_weights(self.model)
    
    def train(self, local_epochs: Optional[int] = None) -> TrainResult:
        """
        本地训练
        
        Args:
            local_epochs: 本地训练轮数
        
        Returns:
            TrainResult 训练结果
        """
        if local_epochs is None:
            local_epochs = self.config.local_epochs
        
        self.model.train()
        
        start_time = time.time()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for epoch in range(local_epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0
            
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                epoch_correct += predicted.eq(target).sum().item()
                epoch_samples += data.size(0)
            
            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples
        
        train_time = time.time() - start_time
        
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        gradient_norm = compute_gradient_norm(self.model)
        
        self.train_loss_history.append(avg_loss)
        self.train_acc_history.append(accuracy)
        
        return TrainResult(
            client_id=self.client_id,
            num_samples=len(self.train_loader.dataset),
            local_epochs=local_epochs,
            loss=avg_loss,
            accuracy=accuracy,
            gradient_norm=gradient_norm,
            train_time=train_time,
            model_weights=self.get_local_weights()
        )
    
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, float]:
        """
        评估模型
        
        Args:
            test_loader: 测试数据加载器
        
        Returns:
            (loss, accuracy)
        """
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                total_correct += predicted.eq(target).sum().item()
                total_samples += data.size(0)
        
        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        
        return avg_loss, accuracy
    
    def get_statistics(self) -> Dict:
        """获取客户端统计信息"""
        return {
            'client_id': self.client_id,
            'num_samples': len(self.train_loader.dataset),
            'train_loss_history': self.train_loss_history.copy(),
            'train_acc_history': self.train_acc_history.copy()
        }


class MaliciousClient(FLClient):
    """
    恶意客户端
    支持多种投毒攻击：标签翻转、Sign Flip、梯度噪声、梯度缩放
    """

    def __init__(
        self,
        client_id: int,
        model: nn.Module,
        train_loader: DataLoader,
        config: Optional[ClientConfig] = None,
        attack_type: str = "label_flip",
        noise_scale: float = 0.1,
        scale_factor: float = 5.0,
        sign_flip_factor: float = -1.0,
        gauss_noise_factor: float = 5.0
    ):
        super().__init__(client_id, model, train_loader, config)
        self.attack_type = attack_type
        self.noise_scale = noise_scale
        self.scale_factor = scale_factor
        self.sign_flip_factor = sign_flip_factor
        self.gauss_noise_factor = gauss_noise_factor
        self.is_malicious = True

    def train(self, local_epochs: Optional[int] = None) -> TrainResult:
        if local_epochs is None:
            local_epochs = self.config.local_epochs

        self.model.train()

        start_time = time.time()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(local_epochs):
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()

                output = self.model(data)
                loss = self.criterion(output, target)

                loss.backward()

                if self.attack_type == "gradient_noise":
                    self._poison_gradient_noise()
                elif self.attack_type == "gradient_scale":
                    self._poison_gradient_scale()
                elif self.attack_type == "sign_flip":
                    self._poison_sign_flip()
                elif self.attack_type == "gauss_noise_strong":
                    self._poison_gauss_noise_strong()
                elif self.attack_type == "gradient_scale_moderate":
                    self._poison_gradient_scale_moderate()
                elif self.attack_type == "gradient_scale_extreme":
                    self._poison_gradient_scale_extreme()
                elif self.attack_type == "gauss_noise_moderate":
                    self._poison_gauss_noise_moderate()

                self.optimizer.step()

                total_loss += loss.item() * data.size(0)
                _, predicted = output.max(1)
                total_correct += predicted.eq(target).sum().item()
                total_samples += data.size(0)

        train_time = time.time() - start_time

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples

        gradient_norm = compute_gradient_norm(self.model)

        self.train_loss_history.append(avg_loss)
        self.train_acc_history.append(accuracy)

        return TrainResult(
            client_id=self.client_id,
            num_samples=len(self.train_loader.dataset),
            local_epochs=local_epochs,
            loss=avg_loss,
            accuracy=accuracy,
            gradient_norm=gradient_norm,
            train_time=train_time,
            model_weights=self.get_local_weights()
        )

    def _poison_gradient_noise(self):
        for param in self.model.parameters():
            if param.grad is not None:
                grad_std = param.grad.std().item()
                if grad_std > 1e-8:
                    noise = torch.randn_like(param.grad) * grad_std * self.noise_scale
                    param.grad.add_(noise)
        
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)

    def _poison_gradient_scale(self):
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.mul_(self.scale_factor)

    def _poison_sign_flip(self):
        """
        Sign Flip 攻击：翻转所有梯度符号
        让优化器向相反方向更新，直接破坏模型收敛
        """
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.mul_(self.sign_flip_factor)

    def _poison_gauss_noise_strong(self):
        """
        强高斯噪声攻击：添加大幅值高斯噪声到梯度
        噪声标准差 = 原始梯度标准差 × gauss_noise_factor
        """
        for param in self.model.parameters():
            if param.grad is not None and param.grad.numel() > 0:
                grad_std = param.grad.std().item()
                if grad_std > 1e-8:
                    noise = torch.randn_like(param.grad) * grad_std * self.gauss_noise_factor
                    param.grad.add_(noise)

    def _poison_gradient_scale_moderate(self):
        """
        中等梯度缩放攻击：放大梯度 1.5 倍
        适度破坏模型收敛，但不导致完全崩溃
        """
        MODERATE_SCALE = 1.5
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.mul_(MODERATE_SCALE)

    def _poison_gradient_scale_extreme(self):
        """
        极端梯度缩放攻击：放大梯度 2.0 倍
        显著破坏模型收敛
        """
        EXTREME_SCALE = 2.0
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad.mul_(EXTREME_SCALE)

    def _poison_gauss_noise_moderate(self):
        """
        中等高斯噪声攻击：添加中等幅值噪声
        噪声标准差 = 原始梯度标准差 × 3.0
        """
        MODERATE_NOISE_FACTOR = 3.0
        for param in self.model.parameters():
            if param.grad is not None and param.grad.numel() > 0:
                grad_std = param.grad.std().item()
                if grad_std > 1e-8:
                    noise = torch.randn_like(param.grad) * grad_std * MODERATE_NOISE_FACTOR
                    param.grad.add_(noise)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    
    print("=" * 50)
    print("客户端测试")
    print("=" * 50)
    
    from .data import get_data_loaders
    from .models import get_model
    
    client_loaders, test_loader, _ = get_data_loaders(
        dataset_name="MNIST",
        num_clients=5,
        batch_size=32
    )
    
    model = get_model("CNN", "MNIST", device)
    
    client = FLClient(
        client_id=0,
        model=model,
        train_loader=client_loaders[0],
        config=ClientConfig(client_id=0, device=device)
    )
    
    print(f"\n客户端 0 数据量: {len(client_loaders[0].dataset)}")
    
    result = client.train(local_epochs=1)
    print(f"\n训练结果:")
    print(f"  损失: {result.loss:.4f}")
    print(f"  准确率: {result.accuracy:.4f}")
    print(f"  训练时间: {result.train_time:.2f}s")
    
    print("\n" + "=" * 50)
