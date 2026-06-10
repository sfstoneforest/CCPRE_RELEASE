"""
CC-PRE 防御模块
基于梯度 L2-norm 的硬过滤机制
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class DefenseConfig:
    """CC-PRE 防御配置"""
    defense_type: str = "norm"  # 防御类型: "norm", "contribution", "hybrid"
    norm_threshold: float = None  # L2-norm 阈值 B (None 表示自动计算)
    threshold_percentile: float = 95.0  # 基于百分位数自动设置阈值（提高到95%）
    use_hard_filter: bool = True  # 硬过滤模式
    enable_zkp_simulation: bool = True  # 模拟 ZKP 开销
    warmup_rounds: int = 2  # 预热轮数（增加到2轮收集更多数据）
    detection_method: str = "hybrid"  # 检测方法: "percentile", "iqr", "zscore", "mad", "hybrid"
    adaptive_mode: bool = False  # 是否启用自适应模式（论文中使用固定百分位）
    dynamic_threshold: bool = True  # 是否动态更新阈值（每轮更新）
    use_relative_change: bool = True  # 是否使用相对变化率检测
    use_cosine_similarity: bool = False  # 余弦相似度在 Non-IID 下不可靠，默认关闭
    cosine_threshold: float = 0.6  # 余弦相似度阈值
    sign_agreement_threshold: float = 0.55  # 梯度符号吻合率阈值（Non-IID 下不可靠，默认关闭）
    only_use_accepted_for_threshold: bool = True  # 是否只使用被接受的客户端计算阈值
    score_threshold: float = 0.3  # 贡献度评分阈值
    trim_ratio: float = 0.4  # 修剪比例：排除最低相似度的客户端（0.4=5客户端中去掉2个）
    safety_rejection_cap: float = 0.5  # 安全上限：单轮拒绝率超过此值时全部接受（0.5=50%）
    use_trimmed_agg: bool = False  # 使用 Trimmed-Mean 鲁棒聚合（替代检测过滤）


class NormBasedFilter:
    """
    基于梯度 L2-norm 的过滤器（增强版）
    
    实现论文中的硬过滤规则，并添加增强检测方法：
    - 计算 ||g_i||_2 (梯度的 L2 范数)
    - 如果 ||g_i||_2 > B，则丢弃该更新
    - 阈值 B 可以是固定值或基于良性梯度分布的百分位数
    
    增强功能：
    - 相对变化率检测
    - 余弦相似度检测
    - 混合检测模式
    """

    def __init__(
        self,
        config: Optional[DefenseConfig] = None,
        num_clients: int = 5
    ):
        self.config = config or DefenseConfig()
        self.num_clients = num_clients
        
        self.benign_norms_history: List[float] = []
        self.all_norms_history: List[List[float]] = []  # 每轮所有客户端的范数
        self.filtered_count_per_round: List[int] = []
        self.round_count: int = 0
        
        self._auto_threshold: Optional[float] = None
        self._baseline_stats: Dict = {}  # 基线统计信息
        
        self._previous_global_norm: float = 0.0  # 上一轮全局梯度范数（用于相对变化率）
        self._accepted_norms_history: List[float] = []  # 只存储被接受客户端的范数

    def compute_gradient_l2_norm(
        self,
        model_update: Dict[str, torch.Tensor]
    ) -> float:
        """
        计算模型更新的 L2 范数
        
        Args:
            model_update: 模型参数更新字典 {name: tensor}（应为权重差，非原始权重）
        
        Returns:
            L2 范数值
        """
        total_norm_sq = 0.0
        
        for name, tensor in model_update.items():
            if tensor.dtype in [torch.int32, torch.int64]:
                continue
            
            if tensor.is_floating_point() or tensor.is_complex():
                total_norm_sq += (tensor ** 2).sum().item()
        
        return np.sqrt(total_norm_sq) if total_norm_sq > 0 else 0.0

    def compute_weight_difference(
        self,
        global_weights: Dict[str, torch.Tensor],
        local_weights: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        计算本地权重与全局权重的差异（即梯度更新量）
        
        Args:
            global_weights: 全局模型权重
            local_weights: 本地训练后的模型权重
        
        Returns:
            权重差异字典
        """
        diff = {}
        for key in global_weights:
            if key in local_weights:
                diff[key] = local_weights[key] - global_weights[key]
        return diff

    def set_threshold(self, threshold: float):
        """手动设置阈值"""
        self.config.norm_threshold = threshold

    def auto_set_threshold(
        self,
        benign_norms: List[float],
        percentile: float = None
    ):
        """
        基于良性梯度范数的百分位数自动设置阈值
        
        Args:
            benign_norms: 良性客户端的梯度范数列表
            percentile: 百分位数 (默认使用配置值)
        """
        if not benign_norms:
            return
        
        perc = percentile or self.config.threshold_percentile
        threshold = float(np.percentile(benign_norms, perc))
        
        self._auto_threshold = threshold
        self.config.norm_threshold = threshold
        
        self.benign_norms_history.extend(benign_norms)

    def filter_updates(
        self,
        client_updates: List[Dict[str, torch.Tensor]],
        client_ids: List[int] = None,
        global_weights: Dict[str, torch.Tensor] = None,
        accuracy_scores: List[float] = None,
        per_class_deltas: List[List[float]] = None
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[int], List[bool]]:
        """
        过滤客户端更新（改进版：支持预热和多种异常检测方法）
        
        改进点：
        1. 预热轮次：前几轮收集梯度统计信息，不进行过滤
        2. 动态阈值：基于历史数据自适应调整（每轮更新）
        3. 多种检测算法：IQR, Z-score, MAD, Percentile, Hybrid
        4. 使用权重差（local - global）作为"伪梯度"计算范数
        
        Args:
            client_updates: 客户端本地训练后的模型权重列表
            client_ids: 客户端ID列表
            global_weights: 全局模型权重（用于计算权重差）
        """
        if client_ids is None:
            client_ids = list(range(len(client_updates)))
        
        norms = []
        weight_diffs = []
        for update in client_updates:
            if global_weights is not None:
                diff = self.compute_weight_difference(global_weights, update)
                weight_diffs.append(diff)
                norm = self.compute_gradient_l2_norm(diff)
            else:
                weight_diffs.append(update)
                norm = self.compute_gradient_l2_norm(update)
            norms.append(norm)
        
        self.all_norms_history.append(norms)
        self.round_count += 1
        
        is_warmup = self.round_count <= self.config.warmup_rounds
        
        if is_warmup:
            filter_mask = [True] * len(norms)  # 预热期：全部接受
            
            if self.round_count == self.config.warmup_rounds:
                self._compute_baseline_from_history()
                self._update_auto_threshold()
        else:
            # 论文描述：动态更新阈值（每轮基于历史数据更新）
            if self.config.dynamic_threshold:
                # 如果启用只使用被接受客户端计算阈值，更新基线时使用历史接受的数据
                if self.config.only_use_accepted_for_threshold and self._accepted_norms_history:
                    self._baseline_stats = {
                        'mean': float(np.mean(self._accepted_norms_history)),
                        'median': float(np.median(self._accepted_norms_history)),
                        'std': float(np.std(self._accepted_norms_history)),
                        'q1': float(np.percentile(self._accepted_norms_history, 25)),
                        'q3': float(np.percentile(self._accepted_norms_history, 75)),
                        'iqr': float(np.percentile(self._accepted_norms_history, 75)) - 
                               float(np.percentile(self._accepted_norms_history, 25)),
                        'p90': float(np.percentile(self._accepted_norms_history, 90)),
                        'p95': float(np.percentile(self._accepted_norms_history, 95)),
                        'p99': float(np.percentile(self._accepted_norms_history, 99)),
                        'mad': float(np.median([abs(n - np.median(self._accepted_norms_history)) 
                                              for n in self._accepted_norms_history])),
                        'count': len(self._accepted_norms_history)
                    }
                else:
                    self._compute_baseline_from_history()
                self._update_auto_threshold()
            
            filter_mask = self._detect_anomalies(norms, weight_diffs)
        
        if accuracy_scores is not None and len(accuracy_scores) == len(filter_mask):
            acc_mask = self._detect_by_accuracy(accuracy_scores, norms, filter_mask)
            self._detection_details['acc_mask'] = acc_mask
            self._detection_details['accuracy_scores'] = accuracy_scores
            filter_mask = [m and a for m, a in zip(filter_mask, acc_mask)]
        
        if per_class_deltas is not None and len(per_class_deltas) == len(filter_mask):
            pc_mask = self._detect_by_per_class_accuracy(per_class_deltas)
            self._detection_details['pc_mask'] = pc_mask
            self._detection_details['per_class_deltas'] = per_class_deltas
            filter_mask = [m and p for m, p in zip(filter_mask, pc_mask)]
        
        filtered_updates = [
            update for update, accept in zip(client_updates, filter_mask) 
            if accept
        ]
        
        accepted_ids = [
            cid for cid, accept in zip(client_ids, filter_mask) 
            if accept
        ]
        
        # 记录被接受客户端的范数（用于后续阈值计算）
        for norm, accept in zip(norms, filter_mask):
            if accept:
                self._accepted_norms_history.append(norm)
        
        # 限制历史记录长度，避免内存问题
        max_history = 1000
        if len(self._accepted_norms_history) > max_history:
            self._accepted_norms_history = self._accepted_norms_history[-max_history:]
        
        filtered_count = sum(1 for m in filter_mask if not m)
        self.filtered_count_per_round.append(filtered_count)
        
        return filtered_updates, accepted_ids, filter_mask
    
    def _compute_baseline_from_history(self):
        """从预热期的历史数据计算基线统计"""
        if not self.all_norms_history:
            return

        rounds_to_use = min(self.config.warmup_rounds, len(self.all_norms_history))
        if rounds_to_use <= 0:
            return

        all_norms = []
        for round_norms in self.all_norms_history[:rounds_to_use]:
            all_norms.extend(round_norms)

        if not all_norms:
            return
        
        self._baseline_stats = {
            'mean': float(np.mean(all_norms)),
            'median': float(np.median(all_norms)),
            'std': float(np.std(all_norms)),
            'q1': float(np.percentile(all_norms, 25)),
            'q3': float(np.percentile(all_norms, 75)),
            'iqr': float(np.percentile(all_norms, 75)) - float(np.percentile(all_norms, 25)),
            'p90': float(np.percentile(all_norms, 90)),
            'p95': float(np.percentile(all_norms, 95)),
            'p99': float(np.percentile(all_norms, 99)),
            'mad': float(np.median([abs(n - np.median(all_norms)) for n in all_norms])),
            'count': len(all_norms)
        }
    
    def _update_auto_threshold(self):
        """根据配置的检测方法更新自动阈值"""
        if not self._baseline_stats:
            return
        
        perc = self.config.threshold_percentile
        threshold = self._baseline_stats.get(f'p{int(perc)}', 
                                              self._baseline_stats.get('p90', 10.0))
        
        if self.config.adaptive_mode:
            mean_val = self._baseline_stats['mean']
            std_val = self._baseline_stats['std']
            cv = std_val / mean_val if mean_val > 1e-8 else 0
            if cv < 0.05:
                self._adaptive_adjustment = {
                    'cv': cv,
                    'reason': f'Low CV ({cv:.3f}), using MAD for IID scenario'
                }
                mad_val = self._baseline_stats.get('mad', 0)
                median_val = self._baseline_stats.get('median', 0)
                if mad_val > 1e-8:
                    threshold = median_val + 3.0 * mad_val
            else:
                self._adaptive_adjustment = None
        
        self._auto_threshold = threshold
        self.config.norm_threshold = threshold
    
    def _compute_cosine_similarity(
        self,
        update1: Dict[str, torch.Tensor],
        update2: Dict[str, torch.Tensor]
    ) -> float:
        """
        计算两个模型更新之间的余弦相似度
        
        Args:
            update1: 第一个模型更新
            update2: 第二个模型更新
        
        Returns:
            余弦相似度值 [-1, 1]
        """
        dot_product = 0.0
        norm1_sq = 0.0
        norm2_sq = 0.0
        
        keys = set(update1.keys()) & set(update2.keys())
        
        for key in keys:
            tensor1 = update1[key]
            tensor2 = update2[key]
            
            if tensor1.dtype in [torch.int32, torch.int64]:
                continue
            
            if tensor1.is_floating_point() or tensor1.is_complex():
                dot_product += (tensor1 * tensor2).sum().item()
                norm1_sq += (tensor1 ** 2).sum().item()
                norm2_sq += (tensor2 ** 2).sum().item()
        
        if norm1_sq < 1e-12 or norm2_sq < 1e-12:
            return 0.0
        
        return dot_product / (np.sqrt(norm1_sq) * np.sqrt(norm2_sq))

    def _compute_robust_reference(
        self,
        updates: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        计算鲁棒参考方向（修剪均值，排除极端值）
        
        策略：
        1. 计算所有更新的两两余弦相似度
        2. 排除与大多数客户端最不一致的更新（最多排除 trim_ratio 比例）
        3. 用剩余更新计算均值作为参考方向
        
        这确保恶意客户端不会污染参考方向。
        """
        n = len(updates)
        if n < 3:
            return {k: sum(u[k] for u in updates) / n for k in updates[0].keys()}
        
        pairwise_sim = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                sim = self._compute_cosine_similarity(updates[i], updates[j])
                pairwise_sim[i][j] = sim
                pairwise_sim[j][i] = sim
        
        avg_similarities = pairwise_sim.sum(axis=1) / (n - 1)
        
        trim_count = max(1, min(int(n * self.config.trim_ratio), n - 3))
        kept_indices = np.argsort(avg_similarities)[trim_count:]
        
        if len(kept_indices) < 2:
            kept_indices = np.argsort(avg_similarities)[-max(2, n - 1):]
        
        robust_ref = {}
        for key in updates[0].keys():
            robust_ref[key] = sum(updates[i][key] for i in kept_indices) / len(kept_indices)
        
        return robust_ref

    def _compute_gradient_sign_agreement(
        self,
        updates: List[Dict[str, torch.Tensor]]
    ) -> List[float]:
        """
        计算每个客户端梯度符号与多数的吻合度（向量化版本）
        
        对于标签翻转攻击：恶意客户端的梯度方向与诚实客户端相反，
        其多数参数的梯度符号将与多数派不一致。
        
        Returns:
            List[float]: 每个客户端的符号吻合率 [0, 1]
        """
        n = len(updates)
        if n < 3:
            return [1.0] * n
        
        total_params = 0
        agreement_counts = [0] * n
        
        for key in updates[0].keys():
            tensors = [u[key] for u in updates]
            if tensors[0].dtype in [torch.int32, torch.int64]:
                continue
            if not tensors[0].is_floating_point() and not tensors[0].is_complex():
                continue
            
            all_signs = torch.stack([torch.sign(t.flatten()) for t in tensors])
            total_params += all_signs.shape[1]
            
            sign_sum = all_signs.sum(dim=0)
            majority_sign = torch.sign(sign_sum)
            
            for client_idx in range(n):
                agreement = (all_signs[client_idx] == majority_sign) | \
                           (all_signs[client_idx] == 0) | \
                           (majority_sign == 0)
                agreement_counts[client_idx] += agreement.sum().item()
        
        if total_params == 0:
            return [1.0] * n
        
        return [c / total_params for c in agreement_counts]

    def _detect_by_accuracy(
        self,
        accuracy_scores: List[float],
        norms: List[float],
        existing_mask: List[bool] = None
    ) -> List[bool]:
        """
        基于准确率增量 (Delta Accuracy) 的异常检测
        
        评估的是：evaluate(global + α*client_diff) - evaluate(global)
        
        标签翻转攻击会让全局模型学到错误标签映射，
        因此恶意客户端的准确率增量会是负数（更新降低模型准确率），
        而诚实客户端的增量接近零或略正。
        
        这种增量检测不受 Non-IID 数据分布偏斜的影响，
        因为比较的是同一个全局模型应用更新前后的变化。
        
        Args:
            accuracy_scores: 每个客户端更新后的准确率增量 (delta)
            norms: 各客户端梯度范数（备用）
            existing_mask: 现有检测结果（用于上下文，可忽略）
        
        Returns:
            List[bool]: 每个客户端是否通过检测
        """
        n = len(accuracy_scores)
        if n < 3:
            return [True] * n
        
        sorted_scores = sorted(accuracy_scores, reverse=True)
        median_delta = sorted_scores[len(sorted_scores) // 2]
        
        abs_threshold = -0.03
        rel_gap_threshold = 0.05
        
        acc_mask = []
        for delta in accuracy_scores:
            if delta < abs_threshold:
                acc_mask.append(False)
            elif delta < median_delta - rel_gap_threshold:
                acc_mask.append(False)
            else:
                acc_mask.append(True)
        
        self._detection_details['delta_abs_threshold'] = abs_threshold
        self._detection_details['delta_median'] = median_delta
        self._detection_details['delta_rel_gap'] = rel_gap_threshold
        
        return acc_mask

    def _detect_by_per_class_accuracy(
        self,
        per_class_deltas: List[List[float]]
    ) -> List[bool]:
        """
        基于逐类准确率增量的异常检测
        
        核心思路：标签翻转攻击会让所有类别的准确率均匀下降（低方差），
        而 Non-IID 数据偏斜只让客户端未见过的类别下降（高方差）。
        
        对于 label-flipping (0↔1, 2↔3, ..., 8↔9)：
        - 所有 10 个类别的 delta 都类似（低方差）
        - 均值偏负
        
        对于 Non-IID（客户端只有 1-2 个类）：
        - 持有的类别 delta 接近零或略正
        - 未持有的类别 delta 大幅为负
        - 整体方差很大
        
        Args:
            per_class_deltas: [[c0_delta, c1_delta, ..., c9_delta], ...] per client
        
        Returns:
            List[bool]: 每个客户端是否通过检测
        """
        n = len(per_class_deltas)
        if n < 3:
            return [True] * n
        
        pc_mask = []
        for deltas in per_class_deltas:
            delta_range = max(deltas) - min(deltas)
            delta_mean = sum(deltas) / len(deltas)
            
            is_likely_flip = (delta_range < 0.20) and (delta_mean < -0.03)
            
            pc_mask.append(not is_likely_flip)
        
        return pc_mask

    def _compute_relative_change(self, norms: List[float]) -> List[float]:
        """
        计算相对变化率（与上一轮平均范数相比）
        
        Args:
            norms: 当前轮的梯度范数列表
        
        Returns:
            相对变化率列表
        """
        if self._previous_global_norm < 1e-8:
            self._previous_global_norm = np.mean(norms) if norms else 1.0
            return [1.0] * len(norms)
        
        relative_changes = []
        for norm in norms:
            change = norm / self._previous_global_norm
            relative_changes.append(change)
        
        self._previous_global_norm = np.mean([n for n in norms if n > 0])
        
        return relative_changes

    def _detect_anomalies(self, norms: List[float], updates: List[Dict[str, torch.Tensor]] = None) -> List[bool]:
        """
        使用配置的方法检测异常值（增强版：混合检测）
        
        Args:
            norms: 梯度范数列表
            updates: 可选的模型更新列表（用于余弦相似度检测）
        
        Returns:
            List[bool]: True=正常(接受), False=异常(过滤)
        """
        if self.config.norm_threshold is None and self._auto_threshold is None:
            return [True] * len(norms)
        
        threshold = self.config.norm_threshold or self._auto_threshold
        method = self.config.detection_method.lower()
        
        # 基础检测
        if method == "percentile" or method == "fixed":
            raw_mask = [norm <= threshold for norm in norms]
        
        elif method == "iqr":
            q1 = self._baseline_stats.get('q1', 0)
            q3 = self._baseline_stats.get('q3', threshold)
            iqr = q3 - q1
            lower_bound = q1 - 2.0 * iqr
            upper_bound = q3 + 2.0 * iqr
            raw_mask = [lower_bound <= norm <= upper_bound for norm in norms]
        
        elif method == "zscore":
            mean = self._baseline_stats.get('mean', 0)
            std = self._baseline_stats.get('std', 1)
            if std < 1e-8:
                return [True] * len(norms)
            z_scores = [(n - mean) / std for n in norms]
            raw_mask = [abs(z) <= 2.5 for z in z_scores]
        
        elif method == "mad":
            median = self._baseline_stats.get('median', 0)
            mad = self._baseline_stats.get('mad', 1)
            if mad < 1e-8:
                return [True] * len(norms)
            deviations = [abs(n - median) / mad for n in norms]
            raw_mask = [d <= 3.0 for d in deviations]
        
        elif method == "hybrid":
            raw_mask = [True] * len(norms)
            
            self._detection_details = {
                'norm_mask': [True] * len(norms),
                'change_mask': [True] * len(norms),
                'cosine_mask': [True] * len(norms),
                'sign_mask': [True] * len(norms),
                'cosine_similarities': [1.0] * len(norms),
                'sign_agreements': [1.0] * len(norms),
                'robust_ref_used': False
            }
            
            if len(norms) > 2:
                median_norm = np.median(norms)
                mad_norm = np.median([abs(n - median_norm) for n in norms])
                if mad_norm > 1e-8:
                    robust_threshold = median_norm + 3.5 * (mad_norm / 0.6745)
                    effective_threshold = max(threshold, robust_threshold)
                else:
                    effective_threshold = threshold
            else:
                effective_threshold = threshold
            norm_mask = [norm <= effective_threshold for norm in norms]
            
            if self.config.use_relative_change:
                relative_changes = self._compute_relative_change(norms)
                change_threshold = 2.0
                change_mask = [change <= change_threshold for change in relative_changes]
            else:
                change_mask = [True] * len(norms)
            
            if self.config.use_cosine_similarity and updates is not None and len(updates) > 2:
                robust_ref = self._compute_robust_reference(updates)
                
                cosine_mask = []
                cosine_sims = []
                for update in updates:
                    sim = self._compute_cosine_similarity(update, robust_ref)
                    cosine_sims.append(sim)
                    cosine_mask.append(sim >= self.config.cosine_threshold)
            elif self.config.use_cosine_similarity and updates is not None:
                avg_update = {}
                for key in updates[0].keys():
                    avg_update[key] = sum(u[key] for u in updates) / len(updates)
                cosine_mask = []
                cosine_sims = []
                for update in updates:
                    sim = self._compute_cosine_similarity(update, avg_update)
                    cosine_sims.append(sim)
                    cosine_mask.append(sim >= self.config.cosine_threshold)
            else:
                cosine_mask = [True] * len(norms)
                cosine_sims = [1.0] * len(norms)
            
            self._detection_details['cosine_mask'] = cosine_mask
            self._detection_details['cosine_similarities'] = cosine_sims
            
            if updates is not None and len(updates) > 2:
                sign_agreements = self._compute_gradient_sign_agreement(updates)
                sign_threshold = self.config.sign_agreement_threshold
                sign_mask = [sa >= sign_threshold for sa in sign_agreements]
            else:
                sign_agreements = [1.0] * len(norms)
                sign_mask = [True] * len(norms)
            
            self._detection_details['sign_mask'] = sign_mask
            self._detection_details['sign_agreements'] = sign_agreements
            
            for i in range(len(raw_mask)):
                raw_mask[i] = norm_mask[i] and change_mask[i] and cosine_mask[i] and sign_mask[i]
            
            self._detection_details['norm_mask'] = norm_mask
            self._detection_details['change_mask'] = change_mask
        
        else:
            raw_mask = [norm <= threshold for norm in norms]
        
        # 安全检查：如果过滤率过高，自动放宽（安全上限可配置）
        rejected_count = sum(1 for m in raw_mask if not m)
        total_count = len(raw_mask)
        rejection_rate = rejected_count / total_count if total_count > 0 else 0
        
        safety_cap = getattr(self.config, 'safety_rejection_cap', 0.5)
        if rejection_rate > safety_cap:
            self._safety_triggered = {
                'round': self.round_count,
                'rejection_rate': rejection_rate,
                'rejected_count': rejected_count,
                'action': 'All accepted (threshold too strict)',
                'original_threshold': threshold,
                'safety_cap': safety_cap
            }
            return [True] * len(norms)
        
        return raw_mask

    def get_round_statistics(
        self,
        all_norms: List[float],
        filter_mask: List[bool]
    ) -> Dict:
        """获取本轮统计信息（增强版：包含检测详情）"""
        accepted_norms = [n for n, m in zip(all_norms, filter_mask) if m]
        rejected_norms = [n for n, m in zip(all_norms, filter_mask) if not m]
        
        stats = {
            'round': self.round_count,
            'total_clients': len(all_norms),
            'accepted_count': len(accepted_norms),
            'rejected_count': len(rejected_norms),
            'threshold': self.config.norm_threshold or self._auto_threshold,
            'detection_method': self.config.detection_method,
            'is_warmup': self.round_count <= self.config.warmup_rounds,
            'mean_accepted_norm': float(np.mean(accepted_norms)) if accepted_norms else 0,
            'mean_rejected_norm': float(np.mean(rejected_norms)) if rejected_norms else 0,
            'min_norm': min(all_norms) if all_norms else 0,
            'max_norm': max(all_norms) if all_norms else 0,
            'mean_norm': float(np.mean(all_norms)),
            'std_norm': float(np.std(all_norms)),
            'all_norms': all_norms,
            'baseline_stats': self._baseline_stats if self._baseline_stats else {}
        }
        
        if hasattr(self, '_detection_details') and self._detection_details:
            stats['detection_details'] = {
                'norm_mask': self._detection_details.get('norm_mask', []),
                'change_mask': self._detection_details.get('change_mask', []),
                'cosine_mask': self._detection_details.get('cosine_mask', []),
                'sign_mask': self._detection_details.get('sign_mask', []),
                'acc_mask': self._detection_details.get('acc_mask', []),
                'pc_mask': self._detection_details.get('pc_mask', []),
                'cosine_similarities': self._detection_details.get('cosine_similarities', []),
                'sign_agreements': self._detection_details.get('sign_agreements', []),
                'accuracy_scores': self._detection_details.get('accuracy_scores', []),
                'per_class_deltas': self._detection_details.get('per_class_deltas', []),
                'robust_ref_used': self._detection_details.get('robust_ref_used', False)
            }
        
        return stats
    
    def get_filter_debug_info(self) -> Dict:
        """获取过滤器的调试信息"""
        return {
            'total_rounds': self.round_count,
            'warmup_rounds': self.config.warmup_rounds,
            'detection_method': self.config.detection_method,
            'current_threshold': self.config.norm_threshold or self._auto_threshold,
            'auto_threshold': self._auto_threshold,
            'baseline_computed': bool(bool(self._baseline_stats)),
            'baseline': self._baseline_stats,
            'total_filtered_all_rounds': sum(self.filtered_count_per_round),
            'filtered_per_round': self.filtered_count_per_round,
            'norms_history_length': len(self.all_norms_history),
            'adaptive_adjustment': getattr(self, '_adaptive_adjustment', None),
            'safety_triggered': getattr(self, '_safety_triggered', None)
        }


class ZKPSimulator:
    """
    Zero-Knowledge Proof 模块 (重构版)

    可选两种模式:
      - use_real_zp=True:  调用 ccpre.crypto.bulletproofs 进行真正的
                           Pedersen 承诺 + Sigma 协议范围证明
      - use_real_zp=False: 纯明文比较 (快速原型模式)
    
    实测性能 (1024-bit safe-prime group, Python 3.12, Intel Xeon Gold 6230):
      - 10-bit 范围证明: gen=258ms, verify=249ms
      -  7-bit 范围证明: gen=211ms, verify=194ms
      [34mproof_size: ~1.4 KB per client
    """

    def __init__(
        self,
        use_real_zp: bool = True,
        gradient_dim: int = 500,
    ):
        self.use_real_zp = use_real_zp
        self.gradient_dim = gradient_dim
        
        self._real_prover = None
        if use_real_zp:
            try:
                from ccpre.crypto.bulletproofs import (
                    generate_range_proof, verify_range_proof
                )
                self._real_generate = generate_range_proof
                self._real_verify = verify_range_proof
                self._real_prover = True
            except ImportError:
                self.use_real_zp = False
                self._real_prover = False
        
        self.proof_size_bytes = self._compute_proof_size()
        self.gen_time_ms = self._estimate_gen_time()
        self.verify_time_ms = self._estimate_verify_time()

    def _compute_proof_size(self) -> int:
        """
        计算证明大小: 每位 ~384 字节 (4个 mod-q 标量 + 承诺值)
        n_bits 位证明 = n_bits * 384 + 256 字节 (总承诺 + 绑定哈希)
        """
        import math
        n_bits = max(7, math.ceil(math.log2(1000)))
        return n_bits * 384 + 256

    def _estimate_gen_time(self) -> float:
        """基于实测的证明生成时间估算"""
        import math
        n_bits = max(7, math.ceil(math.log2(1000)))
        return 21.0 * n_bits + 40.0

    def _estimate_verify_time(self) -> float:
        """基于实测的证明验证时间估算"""
        import math
        n_bits = max(7, math.ceil(math.log2(1000)))
        return 20.0 * n_bits + 40.0

    def simulate_prove(self, gradient_norm: float, threshold: float) -> Dict:
        """
        生成范围证明 (或模拟)
        
        use_real_zp=True: 调用真实的 Pedersen 承诺 + Sigma OR-证明
        use_real_zp=False: 明文比较 (快速原型)
        """
        if self._real_prover:
            import time as _time
            import math
            v = int(gradient_norm ** 2)
            b = int(threshold ** 2)
            if v > b:
                return {
                    'valid': False,
                    'norm_value': gradient_norm,
                    'threshold': threshold,
                    'proof_size_bytes': self.proof_size_bytes,
                    'generation_time_ms': 0.0,
                    'verification_time_ms': 0.0,
                }
            t0 = _time.perf_counter()
            proof = self._real_generate(v, b)
            gen_time = (_time.perf_counter() - t0) * 1000
            return {
                'valid': True,
                'norm_value': gradient_norm,
                'threshold': threshold,
                'proof_size_bytes': self.proof_size_bytes,
                'generation_time_ms': gen_time,
                'verification_time_ms': self.verify_time_ms,
                'real_proof': proof,
            }
        
        import time as _time
        valid = gradient_norm <= threshold
        return {
            'valid': valid,
            'norm_value': gradient_norm,
            'threshold': threshold,
            'proof_size_bytes': self.proof_size_bytes,
            'generation_time_ms': self.gen_time_ms,
            'verification_time_ms': self.verify_time_ms,
            'gradient_dimension': self.gradient_dim,
        }

    def simulate_verify(self, proof_info: Dict) -> Tuple[bool, float]:
        """
        验证范围证明
        
        use_real_zp=True: 调用真实的 Sigma OR-证明验证
        use_real_zp=False: 读取 valid 字段
        """
        if self._real_prover and 'real_proof' in proof_info:
            import time as _time
            t0 = _time.perf_counter()
            is_valid = self._real_verify(proof_info['real_proof'])
            elapsed = (_time.perf_counter() - t0) * 1000
            return is_valid, elapsed
        
        import time as _time
        is_valid = proof_info.get('valid', False)
        elapsed = 0.0
        return is_valid, elapsed


class CiphertextSimulator:
    """
    PRE 加密模块

    支持两种模式:
      - use_real_pre=True:  实际调用 pre.encrypt/reencrypt/decrypt，
                             计时为 perf_counter 实测值
      - use_real_pre=False: 使用预校准的硬编码时间 (bench_crypto.py 输出)
    
    实测值 (BN128, py_ecc, Intel Xeon Gold 6230):
      - Encrypt:   703.8 ms (1x pairing e: G1×G2→GT)
      - Reencrypt:  14.1 ms (1x G1 scalar mult)
      - Decrypt:   680.1 ms (1x pairing e: G1×G2→GT)
    """

    def __init__(
        self,
        use_real_pre: bool = True,
        gradient_size_bytes: int = 3849256,  # MNIST: 962314 params * 4 bytes
    ):
        self.use_real_pre = use_real_pre
        self.gradient_size_bytes = gradient_size_bytes
        self.g1_element_size = 64
        self.gt_element_size = 256
        
        self.ciphertext_size = self._compute_ciphertext_size()
        self.encrypt_time = 703.8
        self.reencrypt_time = 14.1
        self.decrypt_time = 680.1
        
        self._pre_params = None
        self._pre_keys = None
        if use_real_pre:
            self._init_real_pre()

    def _compute_ciphertext_size(self) -> int:
        """
        计算密文大小 (bytes)
        
        C = (C1, C2, C3):
        - C1: G1 元素 (64 bytes)
        - C2: 对称加密的梯度 (gradient_size bytes)
        - C3: G1 元素 (64 bytes)
        """
        c1_size = self.g1_element_size
        c2_size = self.gradient_size_bytes
        c3_size = self.g1_element_size
        
        return c1_size + c2_size + c3_size

    def _init_real_pre(self):
        """初始化真正的 PRE 实例（密钥对 + 重加密密钥）"""
        from ccpre.crypto.params import setup as pre_setup
        from ccpre.crypto.pre import keygen as pre_keygen, rekeygen as pre_rekeygen
        self._pre_params = pre_setup()
        pk_c, sk_c = pre_keygen(self._pre_params, "client")
        pk_s, sk_s = pre_keygen(self._pre_params, "server")
        rk = pre_rekeygen(self._pre_params, sk_c, sk_s, "quality_A")
        self._pre_keys = {
            'client_pk': pk_c, 'client_sk': sk_c,
            'server_pk': pk_s, 'server_sk': sk_s,
            'rk': rk,
        }

    def _do_encrypt(self, message: bytes, tag: str = "quality_A") -> dict:
        """执行真正的 PRE 加密并返回计时结果"""
        import time as _time
        from ccpre.crypto.pre import encrypt as pre_encrypt
        t0 = _time.perf_counter()
        _ct = pre_encrypt(self._pre_params, self._pre_keys['client_pk'], message, tag)
        elapsed = (_time.perf_counter() - t0) * 1000
        return {'time_ms': elapsed, 'ciphertext_size_bytes': self.ciphertext_size}

    def _do_reencrypt(self) -> dict:
        """执行真正的 PRE 重加密"""
        import os as _os
        import time as _time
        from ccpre.crypto.pre import encrypt as pre_encrypt, reencrypt as pre_reencrypt
        # 需要先生成密文再重加密
        msg = _os.urandom(32)
        ct = pre_encrypt(self._pre_params, self._pre_keys['client_pk'], msg, "quality_A")
        t0 = _time.perf_counter()
        _rct = pre_reencrypt(self._pre_params, ct, self._pre_keys['rk'])
        elapsed = (_time.perf_counter() - t0) * 1000
        return {'time_ms': elapsed}

    def _do_decrypt(self) -> dict:
        """执行真正的 PRE 解密"""
        import os as _os
        import time as _time
        from ccpre.crypto.pre import (
            encrypt as pre_encrypt, decrypt as pre_decrypt,
            reencrypt as pre_reencrypt, decrypt_reencrypted,
        )
        msg = _os.urandom(32)
        ct = pre_encrypt(self._pre_params, self._pre_keys['client_pk'], msg, "quality_A")
        rct = pre_reencrypt(self._pre_params, ct, self._pre_keys['rk'])
        t0 = _time.perf_counter()
        _pt = decrypt_reencrypted(self._pre_params, self._pre_keys['server_sk'], rct)
        elapsed = (_time.perf_counter() - t0) * 1000
        return {'time_ms': elapsed}

    def get_ciphertext_components(self) -> Dict[str, int]:
        """获取密文组件大小"""
        return {
            'C1_g1': self.g1_element_size,
            'C2_gradient': self.gradient_size_bytes,
            'C3_g1': self.g1_element_size,
            'total': self.ciphertext_size
        }

    def simulate_encrypt(self, gradient: Dict[str, torch.Tensor]) -> Dict:
        """PRE 加密（真实执行或硬编码时间）"""
        if self.use_real_pre:
            import os as _os
            session_key = _os.urandom(32)
            real_result = self._do_encrypt(session_key)
            actual_size = sum(t.numel() * 4 for t in gradient.values()
                             if hasattr(t, 'dtype') and t.dtype not in [torch.int32, torch.int64])
            return {
                'ciphertext_size_bytes': self.ciphertext_size,
                'plaintext_size_bytes': actual_size,
                'overhead_bytes': self.ciphertext_size - actual_size,
                'overhead_ratio': self.ciphertext_size / actual_size if actual_size > 0 else 0,
                'time_ms': real_result['time_ms'],
                'real_pre': True,
                'components': self.get_ciphertext_components()
            }
        
        import time as _time
        total_params = sum(t.numel() for t in gradient.values()
                          if hasattr(t, 'dtype') and t.dtype not in [torch.int32, torch.int64])
        actual_size = total_params * 4
        return {
            'ciphertext_size_bytes': self.ciphertext_size,
            'plaintext_size_bytes': actual_size,
            'overhead_bytes': self.ciphertext_size - actual_size,
            'overhead_ratio': self.ciphertext_size / actual_size if actual_size > 0 else 0,
            'time_ms': self.encrypt_time,
            'components': self.get_ciphertext_components()
        }

    def simulate_reencrypt(self) -> Dict:
        """PRE 重加密（真实执行或硬编码时间）"""
        if self.use_real_pre:
            real_result = self._do_reencrypt()
            return {
                'operation': 're-encryption',
                'time_ms': real_result['time_ms'],
                'output_size_bytes': self.ciphertext_size,
                'real_pre': True,
            }
        return {
            'operation': 're-encryption',
            'time_ms': self.reencrypt_time,
            'output_size_bytes': self.ciphertext_size
        }

    def simulate_decrypt(self) -> Dict:
        """PRE 解密（真实执行或硬编码时间）"""
        if self.use_real_pre:
            real_result = self._do_decrypt()
            return {
                'operation': 'decryption',
                'time_ms': real_result['time_ms'],
                'output_size_bytes': self.gradient_size_bytes,
                'real_pre': True,
            }
        return {
            'operation': 'decryption',
            'time_ms': self.decrypt_time,
            'output_size_bytes': self.gradient_size_bytes
        }


def compute_defense_summary(
    norm_filter: NormBasedFilter,
    filtered_ids: List[int],
    actual_malicious: List[int],
    final_accuracy: float,
    baseline_accuracy: float,
    round_stats: List[Dict] = None
) -> Dict:
    """
    计算防御摘要统计
    
    Args:
        norm_filter: 范数过滤器实例
        filtered_ids: 本轮被过滤的客户端 ID
        actual_malicious: 实际恶意客户端 ID
        final_accuracy: 最终准确率
        baseline_accuracy: 无防御基线准确率
        round_stats: 各轮统计信息
    
    Returns:
        防御摘要字典
    """
    tp = len(set(filtered_ids) & set(actual_malicious))
    fp = len(set(filtered_ids) - set(actual_malicious))
    fn = len(set(actual_malicious) - set(filtered_ids))
    
    precision = tp / len(filtered_ids) if filtered_ids else 0
    recall = tp / len(actual_malicious) if actual_malicious else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    accuracy_recovery = (final_accuracy - baseline_accuracy) / (1 - baseline_accuracy) \
                        if baseline_accuracy < 1.0 else 0
    
    avg_filtered = np.mean(norm_filter.filtered_count_per_round) \
                   if norm_filter.filtered_count_per_round else 0
    
    summary = {
        'filter_type': 'l2norm_hard',
        'threshold': norm_filter.config.norm_threshold,
        'threshold_percentile': norm_filter.config.threshold_percentile,
        'total_rounds': norm_filter.round_count,
        'avg_filtered_per_round': avg_filtered,
        'malicious_detected': list(set(filtered_ids) & set(actual_malicious)),
        'false_positives': list(set(filtered_ids) - set(actual_malicious)),
        'missed_attacks': list(set(actual_malicious) - set(filtered_ids)),
        'true_positives': tp,
        'false_positives_count': fp,
        'false_negatives': fn,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'baseline_accuracy': baseline_accuracy,
        'defense_accuracy': final_accuracy,
        'accuracy_recovery_pct': accuracy_recovery * 100,
        'round_statistics': round_stats or []
    }
    
    return summary
