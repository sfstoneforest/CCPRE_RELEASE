"""
联邦学习聚合算法
实现 FedAvg 等聚合方法
"""

from typing import Dict, List
import torch


def fedavg_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    client_sizes: List[int]
) -> Dict[str, torch.Tensor]:
    """
    FedAvg 聚合
    
    Args:
        client_weights: 客户端权重列表
        client_sizes: 客户端数据量列表
    
    Returns:
        聚合后的全局权重
    """
    if not client_weights:
        raise ValueError("客户端权重列表为空")
    
    total_size = sum(client_sizes)
    weights_normalized = [size / total_size for size in client_sizes]
    
    aggregated_weights = {}
    
    for name in client_weights[0].keys():
        first_tensor = client_weights[0][name]
        
        if first_tensor.dtype in [torch.int32, torch.int64]:
            aggregated_weights[name] = first_tensor.clone()
        else:
            aggregated_weights[name] = torch.zeros_like(first_tensor)
            
            for i, client_w in enumerate(client_weights):
                aggregated_weights[name] += weights_normalized[i] * client_w[name]
    
    return aggregated_weights


def krum_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    client_sizes: List[int],
    num_byzantine: int = 2
) -> Dict[str, torch.Tensor]:
    """
    Krum 鲁棒聚合 (Byzantine-robust)

    Krum [Blanchard et al., NeurIPS 2017] selects the single client whose
    weight vector has the smallest sum of squared distances to its
    `n - num_byzantine - 2` nearest neighbors. The selected client's weights
    are returned verbatim. This is a strong, well-studied baseline for
    Byzantine-robust FL.

    Args:
        client_weights: 客户端权重列表
        client_sizes: 客户端数据量列表（保留接口兼容性，不参与计算）
        num_byzantine: 估计的恶意客户端数量

    Returns:
        被选中客户端的权重
    """
    if not client_weights:
        raise ValueError("客户端权重列表为空")

    n = len(client_weights)
    if n <= 1:
        return client_weights[0]

    flat = []
    for cw in client_weights:
        vec = []
        for name in cw.keys():
            t = cw[name]
            if t.dtype in [torch.int32, torch.int64]:
                continue
            vec.append(t.reshape(-1).float())
        flat.append(torch.cat(vec))

    dists = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dists[i, j] = ((flat[i] - flat[j]) ** 2).sum()

    k = max(1, n - num_byzantine - 2)

    scores = []
    for i in range(n):
        d = dists[i].clone()
        d[i] = float('inf')
        nearest = torch.topk(d, k=k, largest=False).values
        scores.append(nearest.sum().item())

    selected = int(min(range(n), key=lambda i: scores[i]))
    return {k: v.clone() for k, v in client_weights[selected].items()}


def trimmed_mean_aggregate(
    client_weights: List[Dict[str, torch.Tensor]],
    client_sizes: List[int],
    trim_ratio: float = 0.2
) -> Dict[str, torch.Tensor]:
    """
    Trimmed-Mean 鲁棒聚合 (Byzantine-robust)
    
    对每个参数的各个客户端值进行排序，裁剪掉两端极端值后取均值。
    天然抵抗标签翻转等投毒攻击，无需显式检测恶意客户端。
    
    Args:
        client_weights: 客户端权重列表
        client_sizes: 客户端数据量列表
        trim_ratio: 每端裁剪比例（0.2 = 两端各去掉 20%）
    
    Returns:
        聚合后的全局权重
    """
    if not client_weights:
        raise ValueError("客户端权重列表为空")
    
    n = len(client_weights)
    trim_count = max(0, int(n * trim_ratio))
    
    if trim_count == 0 or n - 2 * trim_count < 1:
        return fedavg_aggregate(client_weights, client_sizes)
    
    keep_count = n - 2 * trim_count
    
    aggregated_weights = {}
    
    for name in client_weights[0].keys():
        first_tensor = client_weights[0][name]
        
        if first_tensor.dtype in [torch.int32, torch.int64]:
            aggregated_weights[name] = first_tensor.clone()
        else:
            stacked = torch.stack([cw[name] for cw in client_weights], dim=0)
            
            sorted_vals, _ = torch.sort(stacked, dim=0)
            
            trimmed = sorted_vals[trim_count:trim_count + keep_count]
            
            aggregated_weights[name] = trimmed.mean(dim=0)
    
    return aggregated_weights


def weighted_average(
    values: List[float],
    weights: List[float]
) -> float:
    """
    加权平均
    
    Args:
        values: 值列表
        weights: 权重列表
    
    Returns:
        加权平均值
    """
    if not values:
        return 0.0
    
    total_weight = sum(weights)
    if total_weight == 0:
        return sum(values) / len(values)
    
    return sum(v * w for v, w in zip(values, weights)) / total_weight


def compute_weight_difference(
    old_weights: Dict[str, torch.Tensor],
    new_weights: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """
    计算权重差异
    
    Args:
        old_weights: 旧权重
        new_weights: 新权重
    
    Returns:
        权重差异
    """
    diff = {}
    for name in old_weights.keys():
        diff[name] = new_weights[name] - old_weights[name]
    return diff


def apply_weight_update(
    weights: Dict[str, torch.Tensor],
    update: Dict[str, torch.Tensor],
    lr: float = 1.0
) -> Dict[str, torch.Tensor]:
    """
    应用权重更新
    
    Args:
        weights: 当前权重
        update: 权重更新
        lr: 学习率
    
    Returns:
        更新后的权重
    """
    new_weights = {}
    for name in weights.keys():
        new_weights[name] = weights[name] + lr * update[name]
    return new_weights


if __name__ == "__main__":
    print("=" * 50)
    print("聚合算法测试")
    print("=" * 50)
    
    w1 = {
        'layer1.weight': torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        'layer1.bias': torch.tensor([0.5, 0.5])
    }
    w2 = {
        'layer1.weight': torch.tensor([[2.0, 3.0], [4.0, 5.0]]),
        'layer1.bias': torch.tensor([1.0, 1.0])
    }
    
    aggregated = fedavg_aggregate([w1, w2], [100, 200])
    
    print("\n聚合结果:")
    for name, tensor in aggregated.items():
        print(f"  {name}: {tensor}")
