"""
GPU 优化训练脚本
增大批量大小以充分利用 GPU
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ccpre.fl.data import get_data_loaders
from ccpre.fl.models import get_model, count_parameters
from ccpre.fl.client import FLClient, ClientConfig
from ccpre.fl.server import FLServer, ServerConfig


def gpu_optimized_train():
    print("\n" + "=" * 60)
    print("FedAvg GPU 优化训练")
    print("=" * 60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[设备] {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()
    
    print("\n[配置 - GPU 优化]")
    print("  数据集: MNIST")
    print("  客户端数量: 5")
    print("  训练轮数: 5")
    print("  本地训练轮数: 2")
    print("  批大小: 256 (优化)")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(project_dir, "data")
    
    print("\n[1] 加载数据...")
    print(f"  数据目录: {data_dir}")
    client_loaders, test_loader, partitioner = get_data_loaders(
        dataset_name="MNIST",
        data_dir=data_dir,
        num_clients=5,
        alpha=0.5,
        batch_size=256
    )
    
    stats = partitioner.get_statistics()
    print(f"  训练集: {stats['total_samples']} 样本")
    print(f"  测试集: {len(test_loader.dataset)} 样本")
    
    print("\n[2] 初始化模型...")
    model = get_model("CNN", "MNIST", device)
    print(f"  参数数量: {count_parameters(model):,}")
    
    print("\n[3] 初始化服务器和客户端...")
    server_config = ServerConfig(
        num_clients=5,
        num_rounds=5,
        local_epochs=2,
        device=device
    )
    
    server = FLServer(model, test_loader, server_config)
    
    for client_id, loader in enumerate(client_loaders):
        client_model = get_model("CNN", "MNIST", device)
        client_config = ClientConfig(
            client_id=client_id,
            local_epochs=2,
            device=device
        )
        client = FLClient(client_id, client_model, loader, client_config)
        server.register_client(client)
    
    print(f"  已注册 {len(server.clients)} 个客户端")
    
    print("\n[4] 开始训练...")
    print("-" * 60)
    
    start_time = time.time()
    
    for round_id in range(1, 6):
        result = server.train_round(round_id)
        print(f"Round {round_id}/5 | 测试准确率: {result.test_accuracy:.4f} | 耗时: {result.round_time:.1f}s")
    
    total_time = time.time() - start_time
    
    print("-" * 60)
    print(f"\n[5] 训练完成!")
    print(f"  总耗时: {total_time:.1f}s ({total_time/60:.1f}分钟)")
    print(f"  最终测试准确率: {server.round_history[-1].test_accuracy:.4f}")
    
    if torch.cuda.is_available():
        print(f"  GPU 峰值显存: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")
    
    return server.round_history


if __name__ == "__main__":
    gpu_optimized_train()
