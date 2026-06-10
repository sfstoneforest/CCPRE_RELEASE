"""
联邦学习服务器
"""

import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import copy
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .models import get_model_weights, set_model_weights, get_model
from .client import FLClient, ClientConfig, TrainResult, MaliciousClient
from .aggregation import fedavg_aggregate, weighted_average, trimmed_mean_aggregate
from .defense import (
    NormBasedFilter, DefenseConfig, compute_defense_summary,
    CiphertextSimulator, ZKPSimulator
)


@dataclass
class ServerConfig:
    """服务器配置"""
    num_clients: int = 10
    num_rounds: int = 50
    client_fraction: float = 1.0
    local_epochs: int = 5
    learning_rate: float = 0.01
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class RoundResult:
    """单轮训练结果"""
    round_id: int
    num_participants: int
    train_loss: float
    train_accuracy: float
    test_loss: float
    test_accuracy: float
    round_time: float


class FLServer:
    """
    联邦学习服务器
    """
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        config: Optional[ServerConfig] = None
    ):
        """
        初始化服务器
        
        Args:
            model: 全局模型
            test_loader: 测试数据加载器
            config: 服务器配置
        """
        self.model = model
        self.test_loader = test_loader
        self.config = config or ServerConfig()
        
        self.device = self.config.device
        self.model.to(self.device)
        
        self.global_weights = get_model_weights(self.model)
        
        self.clients: Dict[int, FLClient] = {}
        
        self.round_history: List[RoundResult] = []
        self.criterion = nn.CrossEntropyLoss()
        
        self.defense_enabled = False
        self.norm_filter: Optional[NormBasedFilter] = None
        self.defense_history: List[Dict] = []
        self.filtered_ids_per_round: List[List[int]] = []
    
    def register_client(self, client: FLClient):
        """注册客户端"""
        self.clients[client.client_id] = client
    
    def get_global_weights(self) -> Dict[str, torch.Tensor]:
        """获取全局模型权重"""
        return copy.deepcopy(self.global_weights)
    
    def update_global_weights(self, new_weights: Dict[str, torch.Tensor]):
        """更新全局模型权重"""
        self.global_weights = copy.deepcopy(new_weights)
        set_model_weights(self.model, self.global_weights)
    
    def select_clients(self) -> List[int]:
        """选择参与本轮训练的客户端"""
        import random
        
        num_select = max(1, int(self.config.num_clients * self.config.client_fraction))
        all_clients = list(self.clients.keys())
        
        return random.sample(all_clients, min(num_select, len(all_clients)))
    
    def evaluate(self) -> Tuple[float, float]:
        """
        评估全局模型
        
        Returns:
            (loss, accuracy)
        """
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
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
    
    def evaluate_per_class(self) -> Tuple[float, List[float]]:
        """
        评估全局模型，返回总体准确率和逐类准确率
        
        Returns:
            (overall_accuracy, [class_0_acc, class_1_acc, ..., class_9_acc])
        """
        self.model.eval()
        
        num_classes = 10
        class_correct = [0] * num_classes
        class_total = [0] * num_classes
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                _, predicted = output.max(1)
                
                total_correct += predicted.eq(target).sum().item()
                total_samples += data.size(0)
                
                for c in range(num_classes):
                    mask = (target == c)
                    class_total[c] += mask.sum().item()
                    class_correct[c] += (predicted[mask] == c).sum().item()
        
        per_class_acc = [
            class_correct[c] / max(class_total[c], 1) 
            for c in range(num_classes)
        ]
        overall_acc = total_correct / total_samples
        
        return overall_acc, per_class_acc
    
    def evaluate_client_update_per_class(
        self, 
        diff_weights: Dict[str, torch.Tensor],
        num_samples: int = 1,
        total_samples: int = 1
    ) -> Tuple[float, List[float]]:
        """
        评估应用客户端更新后全局模型准确率的变化量（总体+逐类）
        
        Returns:
            (overall_delta, [class_0_delta, ..., class_9_delta])
        """
        try:
            _, baseline_per_class = self.evaluate_per_class()
        except Exception:
            return 0.0, [0.0] * 10
        
        alpha = max(0.05, min(0.4, num_samples / max(total_samples, 1)))
        
        saved_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        
        try:
            current_state = self.model.state_dict()
            for key, diff in diff_weights.items():
                if key in current_state and diff is not None:
                    current_state[key] = current_state[key] + alpha * diff.to(self.device)
            self.model.load_state_dict(current_state)
            
            _, new_per_class = self.evaluate_per_class()
            
            per_class_deltas = [
                new_per_class[i] - baseline_per_class[i]
                for i in range(10)
            ]
            overall_delta = sum(per_class_deltas) / len(per_class_deltas)
            
            return overall_delta, per_class_deltas
        finally:
            for key, val in saved_state.items():
                saved_state[key] = val.to(self.device)
            self.model.load_state_dict(saved_state)
    
    def train_round(
        self,
        round_id: int,
        selected_clients: Optional[List[int]] = None
    ) -> RoundResult:
        """
        执行一轮联邦训练

        Args:
            round_id: 轮次 ID
            selected_clients: 选中的客户端列表

        Returns:
            RoundResult 本轮训练结果
        """
        return self.train_round_custom(
            round_id,
            selected_clients=selected_clients,
            aggregate_fn=lambda w, s: fedavg_aggregate(w, s),
            aggregation_name='fedavg'
        )

    def train_round_custom(
        self,
        round_id: int,
        aggregate_fn,
        aggregation_name: str = 'custom',
        selected_clients: Optional[List[int]] = None
    ) -> RoundResult:
        """使用自定义聚合函数执行一轮联邦训练"""
        start_time = time.time()

        if selected_clients is None:
            selected_clients = self.select_clients()

        client_weights_list = []
        client_sizes = []
        client_losses = []
        client_accs = []

        for client_id in selected_clients:
            client = self.clients[client_id]

            client.set_global_weights(self.global_weights)

            result = client.train()

            client_weights_list.append(result.model_weights)
            client_sizes.append(result.num_samples)
            client_losses.append(result.loss)
            client_accs.append(result.accuracy)

        new_global_weights = aggregate_fn(client_weights_list, client_sizes)
        self.update_global_weights(new_global_weights)

        train_loss = weighted_average(client_losses, client_sizes)
        train_accuracy = weighted_average(client_accs, client_sizes)

        test_loss, test_accuracy = self.evaluate()

        round_time = time.time() - start_time

        result = RoundResult(
            round_id=round_id,
            num_participants=len(selected_clients),
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            test_loss=test_loss,
            test_accuracy=test_accuracy,
            round_time=round_time
        )

        self.round_history.append(result)
        result.aggregation = aggregation_name
        return result
    
    def enable_defense(self, config: Optional[DefenseConfig] = None):
        """启用 CC-PRE 防御机制 (L2-norm 硬过滤 + 真实密码学开销测量)"""
        self.defense_enabled = True
        self.norm_filter = NormBasedFilter(
            config=config or DefenseConfig(),
            num_clients=len(self.clients)
        )
        self.cipher_sim = CiphertextSimulator()
        self.zkp_sim = ZKPSimulator()
    
    def get_malicious_client_ids(self) -> List[int]:
        """获取恶意客户端 ID 列表"""
        return [
            cid for cid, client in self.clients.items()
            if isinstance(client, MaliciousClient) or getattr(client, 'is_malicious', False)
        ]
    
    def train_round_with_defense(
        self,
        round_id: int,
        selected_clients: Optional[List[int]] = None
    ) -> RoundResult:
        """执行带 CC-PRE 防御的联邦训练轮次 (L2-norm 硬过滤)"""
        
        start_time = time.time()
        
        if selected_clients is None:
            selected_clients = self.select_clients()
        
        client_weights_list = []
        client_sizes = []
        client_losses = []
        client_accs = []
        
        for client_id in selected_clients:
            client = self.clients[client_id]
            
            client.set_global_weights(self.global_weights)
            
            result = client.train()
            
            client_weights_list.append(result.model_weights)
            client_sizes.append(result.num_samples)
            client_losses.append(result.loss)
            client_accs.append(result.accuracy)
        
        all_norms = [self.norm_filter.compute_gradient_l2_norm(w) for w in client_weights_list]
        
        if self.norm_filter.config.use_trimmed_agg:
            new_global_weights = trimmed_mean_aggregate(
                client_weights_list, client_sizes,
                trim_ratio=self.norm_filter.config.trim_ratio
            )
            filter_mask = [True] * len(client_weights_list)
            accepted_ids = selected_clients
            rejected_ids = []
            
            self.norm_filter.round_count += 1
            self.norm_filter.all_norms_history.append(all_norms)
            
            self.update_global_weights(new_global_weights)
            
            train_loss = weighted_average(client_losses, client_sizes)
            train_accuracy = weighted_average(client_accs, client_sizes)
            test_loss, test_accuracy = self.evaluate()
            round_time = time.time() - start_time
            
            round_stats = self.norm_filter.get_round_statistics(all_norms, filter_mask)
            
            defense_record = {
                'round': round_id,
                'selected_clients': selected_clients,
                'accepted_clients': accepted_ids,
                'rejected_clients': rejected_ids,
                'filter_mask': filter_mask,
                'gradient_norms': all_norms,
                'threshold': self.norm_filter.config.norm_threshold,
                'statistics': round_stats,
                'crypto_overhead_ms': 0.0,
                'aggregation': 'trimmed_mean'
            }
            self.defense_history.append(defense_record)
            self.filtered_ids_per_round.append(rejected_ids)
            
            result = RoundResult(
                round_id=round_id,
                num_participants=len(selected_clients),
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                test_loss=test_loss,
                test_accuracy=test_accuracy,
                round_time=round_time
            )
            self.round_history.append(result)
            return result
        
        accuracy_scores = None
        per_class_deltas = None
        if self.norm_filter.round_count >= self.norm_filter.config.warmup_rounds:
            weight_diffs = [
                self.norm_filter.compute_weight_difference(self.global_weights, w)
                for w in client_weights_list
            ]
            accuracy_scores = []
            per_class_deltas = []
            for diff, num_s, total_s in zip(weight_diffs, client_sizes, 
                                             [sum(client_sizes)] * len(client_sizes)):
                try:
                    overall_delta, pc_deltas = self.evaluate_client_update_per_class(
                        diff, num_s, total_s
                    )
                    accuracy_scores.append(overall_delta)
                    per_class_deltas.append(pc_deltas)
                except Exception:
                    accuracy_scores.append(-1.0)
                    per_class_deltas.append([0.0] * 10)
        
        crypto_overhead = 0.0
        if hasattr(self, 'cipher_sim') and hasattr(self, 'zkp_sim'):
            for weights in client_weights_list:
                enc_result = self.cipher_sim.simulate_encrypt(weights)
                reenc_result = self.cipher_sim.simulate_reencrypt()
                crypto_overhead += enc_result['time_ms'] + reenc_result['time_ms']
            
            round_threshold = (self.norm_filter.config.norm_threshold 
                              or self.norm_filter._auto_threshold 
                              or np.mean(all_norms))
            for norm in all_norms:
                prove_result = self.zkp_sim.simulate_prove(norm, round_threshold)
                verify_result = self.zkp_sim.simulate_verify(prove_result)
                crypto_overhead += prove_result.get('generation_time_ms', 0) + verify_result[1]
        
        filtered_updates, accepted_ids, filter_mask = self.norm_filter.filter_updates(
            client_updates=client_weights_list,
            client_ids=selected_clients,
            global_weights=self.global_weights,
            accuracy_scores=accuracy_scores,
            per_class_deltas=per_class_deltas
        )
        
        rejected_ids = [cid for cid, accept in zip(selected_clients, filter_mask) if not accept]
        
        if len(filtered_updates) > 0:
            accepted_sizes = [client_sizes[selected_clients.index(aid)] for aid in accepted_ids]
            new_global_weights = fedavg_aggregate(filtered_updates, accepted_sizes)
        else:
            new_global_weights = self.global_weights
        
        self.update_global_weights(new_global_weights)
        
        accepted_losses = [client_losses[selected_clients.index(aid)] for aid in accepted_ids]
        accepted_sizes = [client_sizes[selected_clients.index(aid)] for aid in accepted_ids]
        train_loss = weighted_average(accepted_losses, accepted_sizes) if accepted_losses else 0.0
        
        accepted_accs = [client_accs[selected_clients.index(aid)] for aid in accepted_ids]
        train_accuracy = weighted_average(accepted_accs, accepted_sizes) if accepted_accs else 0.0
        
        test_loss, test_accuracy = self.evaluate()
        
        round_time = time.time() - start_time
        
        round_stats = self.norm_filter.get_round_statistics(all_norms, filter_mask)
        
        defense_record = {
            'round': round_id,
            'selected_clients': selected_clients,
            'accepted_clients': accepted_ids,
            'rejected_clients': rejected_ids,
            'filter_mask': filter_mask,
            'gradient_norms': all_norms,
            'threshold': self.norm_filter.config.norm_threshold,
            'statistics': round_stats,
            'crypto_overhead_ms': crypto_overhead
        }
        self.defense_history.append(defense_record)
        self.filtered_ids_per_round.append(rejected_ids)
        
        result = RoundResult(
            round_id=round_id,
            num_participants=len(selected_clients),
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            test_loss=test_loss,
            test_accuracy=test_accuracy,
            round_time=round_time
        )
        
        self.round_history.append(result)
        
        return result
    
    def train_with_defense(self, num_rounds=None, verbose=True) -> List[RoundResult]:
        """带 CC-PRE 防御的完整训练"""
        if not self.defense_enabled:
            raise ValueError("防御未启用，请先调用 enable_defense()")
        
        if num_rounds is None:
            num_rounds = self.config.num_rounds
        
        if verbose:
            agg_method = "Trimmed-Mean 鲁棒聚合" if self.norm_filter.config.use_trimmed_agg else "L2-norm 硬过滤"
            print("=" * 60)
            print(f"开始 CC-PRE 防御训练: {num_rounds} 轮, {len(self.clients)} 客户端")
            print(f"  防御类型: {agg_method}")
            if self.norm_filter.config.use_trimmed_agg:
                print(f"  裁剪比例: {self.norm_filter.config.trim_ratio}")
            else:
                print(f"  阈值百分位: {self.norm_filter.config.threshold_percentile}%")
            print("=" * 60)
        
        for round_id in range(1, num_rounds + 1):
            result = self.train_round_with_defense(round_id)
            
            if verbose and len(self.defense_history) > 0:
                record = self.defense_history[-1]
                print(f"\nRound {round_id}/{num_rounds}")
                print(f"  参与客户端: {result.num_participants}")
                
                norm_str = ", ".join([f"C{i}:{n:.2f}" for i, n in enumerate(record['gradient_norms'])])
                print(f"  梯度 L2 范数: [{norm_str}]")
                
                if record['rejected_clients']:
                    print(f"  🚫 过滤客户端: {record['rejected_clients']}")
                
                stats = record['statistics']
                if record.get('aggregation') == 'trimmed_mean':
                    print(f"  聚合方式: Trimmed-Mean (裁剪={self.norm_filter.config.trim_ratio})")
                    print(f"  接受/拒绝: {result.num_participants}/0 (全参与)")
                else:
                    print(f"  接受/拒绝: {stats['accepted_count']}/{stats['rejected_count']}")
                    print(f"  阈值 B: {record['threshold']:.4f}" if record['threshold'] else "  阈值 B: 自动")
                
                det = stats.get('detection_details', {})
                if det:
                    acc_scores = det.get('accuracy_scores', [])
                    if acc_scores:
                        acc_str = ", ".join([f"C{i}:{s:+.3f}" for i, s in enumerate(acc_scores)])
                        print(f"  准确率增量(Δ): [{acc_str}]")
                    if any(not m for m in det.get('acc_mask', [])):
                        acc_reject = [i for i, m in enumerate(det['acc_mask']) if not m]
                        print(f"  Δ准确率拒绝: C{acc_reject}")
                    
                    cos_sims = det.get('cosine_similarities', [])
                    if cos_sims:
                        cos_str = ", ".join([f"C{i}:{s:.3f}" for i, s in enumerate(cos_sims)])
                        print(f"  余弦相似度: [{cos_str}] (阈值={self.norm_filter.config.cosine_threshold})")
                    
                    sign_agrs = det.get('sign_agreements', [])
                    if sign_agrs:
                        sign_str = ", ".join([f"C{i}:{s:.3f}" for i, s in enumerate(sign_agrs)])
                        sign_th = getattr(self.norm_filter.config, 'sign_agreement_threshold', 0.55)
                        print(f"  符号吻合率: [{sign_str}] (阈值={sign_th})")
                    
                    if any(not m for m in det.get('cosine_mask', [])):
                        cos_reject = [i for i, m in enumerate(det['cosine_mask']) if not m]
                        print(f"  余弦拒绝: C{cos_reject}")
                    if any(not m for m in det.get('sign_mask', [])):
                        sign_reject = [i for i, m in enumerate(det['sign_mask']) if not m]
                        print(f"  符号拒绝: C{sign_reject}")
                    
                    pc_deltas = det.get('per_class_deltas', [])
                    if pc_deltas:
                        for ci, pcd in enumerate(pc_deltas):
                            range_val = max(pcd) - min(pcd)
                            mean_val = sum(pcd) / len(pcd)
                            print(f"  逐类Δ C{ci}: 均值={mean_val:+.3f}, 极差={range_val:.3f}")
                    if any(not m for m in det.get('pc_mask', [])):
                        pc_reject = [i for i, m in enumerate(det['pc_mask']) if not m]
                        print(f"  逐类检测拒绝: C{pc_reject}")
                
                print(f"  训练损失: {result.train_loss:.4f}, 准确率: {result.train_accuracy:.4f}")
                print(f"  测试损失: {result.test_loss:.4f}, 准确率: {result.test_accuracy:.4f}")
                print(f"  耗时: {result.round_time:.2f}s")
        
        if verbose:
            print("\n" + "=" * 60)
            print("CC-PRE 防御训练完成!")
            print("=" * 60)
        
        return self.round_history
    
    def get_defense_summary(self) -> Dict:
        """获取防御摘要"""
        if not self.defense_history:
            return {}
        
        all_filtered = []
        for filtered_ids in self.filtered_ids_per_round:
            all_filtered.extend(filtered_ids)
        
        actual_malicious = self.get_malicious_client_ids()
        
        final_acc = self.round_history[-1].test_accuracy if self.round_history else 0.0
        
        round_stats_list = [r['statistics'] for r in self.defense_history]
        
        summary = compute_defense_summary(
            norm_filter=self.norm_filter,
            filtered_ids=all_filtered,
            actual_malicious=actual_malicious,
            final_accuracy=final_acc,
            baseline_accuracy=0.0,
            round_stats=round_stats_list
        )
        
        summary.update({
            'total_filtered_total': len(all_filtered),
            'unique_filtered': list(set(all_filtered)),
            'actual_malicious_count': len(actual_malicious),
            'actual_malicious_ids': actual_malicious,
            'avg_threshold': np.mean([r['threshold'] for r in self.defense_history if r['threshold']])
        })
        
        return summary

    def train(self, num_rounds: Optional[int] = None, verbose: bool = True) -> List[RoundResult]:
        """
        执行完整的联邦训练
        
        Args:
            num_rounds: 训练轮数
            verbose: 是否打印详细信息
        
        Returns:
            训练历史
        """
        if num_rounds is None:
            num_rounds = self.config.num_rounds
        
        if verbose:
            print("=" * 60)
            print(f"开始联邦训练: {num_rounds} 轮, {len(self.clients)} 客户端")
            print("=" * 60)
        
        for round_id in range(1, num_rounds + 1):
            result = self.train_round(round_id)
            
            if verbose:
                print(f"\nRound {round_id}/{num_rounds}")
                print(f"  参与客户端: {result.num_participants}")
                print(f"  训练损失: {result.train_loss:.4f}, 准确率: {result.train_accuracy:.4f}")
                print(f"  测试损失: {result.test_loss:.4f}, 准确率: {result.test_accuracy:.4f}")
                print(f"  耗时: {result.round_time:.2f}s")
        
        if verbose:
            print("\n" + "=" * 60)
            print("训练完成!")
            print("=" * 60)
        
        return self.round_history
    
    def get_training_summary(self) -> Dict:
        """获取训练摘要"""
        if not self.round_history:
            return {}
        
        best_round = max(self.round_history, key=lambda r: r.test_accuracy)
        
        return {
            'num_rounds': len(self.round_history),
            'final_test_accuracy': self.round_history[-1].test_accuracy,
            'final_test_loss': self.round_history[-1].test_loss,
            'best_test_accuracy': best_round.test_accuracy,
            'best_round': best_round.round_id,
            'total_training_time': sum(r.round_time for r in self.round_history)
        }


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    
    print("=" * 50)
    print("服务器测试")
    print("=" * 50)
    
    from .data import get_data_loaders
    from .models import get_model
    
    client_loaders, test_loader, _ = get_data_loaders(
        dataset_name="MNIST",
        num_clients=5,
        batch_size=32
    )
    
    model = get_model("CNN", "MNIST", device)
    
    server = FLServer(model, test_loader, ServerConfig(num_clients=5, num_rounds=2, device=device))
    
    for i, loader in enumerate(client_loaders):
        client_model = get_model("CNN", "MNIST", device)
        client = FLClient(i, client_model, loader, ClientConfig(client_id=i, device=device))
        server.register_client(client)
    
    history = server.train(num_rounds=2)
    
    summary = server.get_training_summary()
    print(f"\n训练摘要:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
