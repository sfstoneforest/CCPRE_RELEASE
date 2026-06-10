"""
多 baseline + 多 seed 联邦学习实验脚本

支持的聚合方法:
  - fedavg       : 原始 FedAvg (无防御)
  - krum         : Krum (Blanchard et al., NeurIPS 2017)
  - trimmed_mean : Trimmed-Mean (Yin et al., ICML 2018)
  - ccpre        : CC-PRE 防御 (L2-norm 过滤 + 准确率增量 + 逐类过滤)

多 seed 模式: 收集所有 seed 数据后统一保存
"""

import os
import sys
import argparse
import json
import time
import random
from datetime import datetime
import math

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ccpre.fl.data import get_data_loaders
from ccpre.fl.models import get_model, count_parameters, get_model_weights, set_model_weights
from ccpre.fl.client import FLClient, ClientConfig
from ccpre.fl.server import FLServer, ServerConfig
from ccpre.fl.attack import create_poisoned_loaders
from ccpre.fl.defense import DefenseConfig
from ccpre.fl.aggregation import fedavg_aggregate, krum_aggregate, trimmed_mean_aggregate


def parse_args():
    p = argparse.ArgumentParser(description='多 baseline 多种子 FL 训练')
    p.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST', 'CIFAR10'])
    p.add_argument('--model', type=str, default='CNN', choices=['CNN', 'MLP'])
    p.add_argument('--num-clients', type=int, default=5)
    p.add_argument('--num-rounds', type=int, default=30)
    p.add_argument('--local-epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--num-malicious', type=int, default=2)
    p.add_argument('--attack-type', type=str, default='label_flip',
                   choices=['label_flip', 'none'])
    p.add_argument('--poison-ratio', type=float, default=1.0)
    p.add_argument('--method', type=str, default='ccpre',
                   choices=['fedavg', 'krum', 'trimmed_mean', 'ccpre'])
    p.add_argument('--num-byzantine', type=int, default=2)
    p.add_argument('--trim-ratio', type=float, default=0.2)
    p.add_argument('--threshold-percentile', type=float, default=95.0)
    p.add_argument('--detection-method', type=str, default='hybrid')
    p.add_argument('--defense-type', type=str, default='hybrid')
    p.add_argument('--warmup-rounds', type=int, default=2)
    p.add_argument('--num-seeds', type=int, default=5)
    p.add_argument('--base-seed', type=int, default=42)
    p.add_argument('--output-file', type=str, required=True)
    p.add_argument('--resume', action='store_true', help='Resume from existing output file (skip completed seeds)')
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--data-dir', type=str, default='./data')
    return p.parse_args()


def evaluate(server):
    test_loss, test_accuracy = server.evaluate()
    return test_loss, test_accuracy


def run_single(args, seed):
    effective_seed = seed
    torch.manual_seed(effective_seed)
    np.random.seed(effective_seed)
    random.seed(effective_seed)

    device = 'cuda' if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'

    client_loaders, test_loader, partitioner = get_data_loaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        num_clients=args.num_clients,
        alpha=args.alpha,
        batch_size=args.batch_size,
        seed=effective_seed
    )

    if args.attack_type == 'label_flip':
        poisoned_loaders, malicious_ids = create_poisoned_loaders(
            client_loaders=client_loaders,
            num_malicious=args.num_malicious,
            poison_ratio=args.poison_ratio,
            num_classes=10,
            seed=effective_seed
        )
    else:
        poisoned_loaders = client_loaders
        rng = random.Random(effective_seed)
        malicious_ids = rng.sample(range(args.num_clients), min(args.num_malicious, args.num_clients))

    global_model = get_model(args.model, args.dataset, device)
    server = FLServer(global_model, test_loader, ServerConfig(
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.lr,
        device=device
    ))

    for client_id, loader in enumerate(poisoned_loaders):
        client_model = get_model(args.model, args.dataset, device)
        cfg = ClientConfig(
            client_id=client_id,
            local_epochs=args.local_epochs,
            learning_rate=args.lr,
            device=device
        )
        client = FLClient(client_id, client_model, loader, cfg)
        server.register_client(client)

    if args.method == 'ccpre':
        dcfg = DefenseConfig(
            defense_type=args.defense_type,
            threshold_percentile=args.threshold_percentile,
            warmup_rounds=args.warmup_rounds,
            detection_method=args.detection_method,
        )
        server.enable_defense(dcfg)

    round_history = []
    start = time.time()
    for r in range(args.num_rounds):
        if args.method == 'fedavg':
            res = server.train_round(r)
        elif args.method == 'ccpre':
            res = server.train_round_with_defense(r)
        elif args.method == 'trimmed_mean':
            res = server.train_round_custom(
                r,
                aggregate_fn=lambda w, s: trimmed_mean_aggregate(w, s, trim_ratio=args.trim_ratio),
                aggregation_name='trimmed_mean'
            )
        elif args.method == 'krum':
            res = server.train_round_custom(
                r,
                aggregate_fn=lambda w, s: krum_aggregate(w, s, num_byzantine=args.num_byzantine),
                aggregation_name='krum'
            )
        else:
            raise ValueError(args.method)

        round_history.append({
            'round': res.round_id,
            'test_accuracy': float(res.test_accuracy),
            'test_loss': float(res.test_loss),
            'train_loss': float(res.train_loss),
            'train_accuracy': float(res.train_accuracy),
        })
    total_time = time.time() - start

    final_acc = round_history[-1]['test_accuracy']
    return {
        'seed': effective_seed,
        'malicious_ids': malicious_ids,
        'method': args.method,
        'dataset': args.dataset,
        'final_test_accuracy': final_acc,
        'final_test_loss': round_history[-1]['test_loss'],
        'best_test_accuracy': max(rh['test_accuracy'] for rh in round_history),
        'best_round': int(np.argmax([rh['test_accuracy'] for rh in round_history])),
        'total_time': total_time,
        'round_history': round_history,
    }


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_file) or '.', exist_ok=True)

    all_results = []
    start_idx = 0
    if getattr(args, 'resume', False) and os.path.exists(args.output_file):
        try:
            with open(args.output_file) as f:
                prev = json.load(f)
            prev_results = prev.get('per_seed_results', [])
            if prev_results and prev.get('config', {}).get('method') == args.method and prev.get('config', {}).get('attack_type') == args.attack_type:
                all_results = prev_results
                start_idx = len(prev_results)
                print(f"\n[resume] loaded {start_idx} existing seeds from {args.output_file}", flush=True)
        except Exception as e:
            print(f"\n[resume] failed to load {args.output_file}: {e}, starting fresh", flush=True)
    print(f"\n=== 多种子实验: {args.method} on {args.dataset} ({args.num_seeds} seeds, start={start_idx}) ===", flush=True)
    for i in range(start_idx, args.num_seeds):
        seed = args.base_seed + i
        print(f"\n[seed {i+1}/{args.num_seeds}] seed={seed}", flush=True)
        r = run_single(args, seed)
        all_results.append(r)
        print(f"  final_acc = {r['final_test_accuracy']*100:.2f}%, malicious = {r['malicious_ids']}", flush=True)

        intermediate = {
            'config': vars(args),
            'method': args.method,
            'dataset': args.dataset,
            'attack_type': args.attack_type,
            'aggregated_summary': {},
            'round_mean_accuracy': [],
            'round_std_accuracy': [],
            'per_seed_results': all_results,
            'num_seeds_completed': len(all_results),
        }
        if len(all_results) > 0:
            accs = [x['final_test_accuracy'] for x in all_results]
            per_round = np.array([[x['test_accuracy'] for x in res['round_history']] for res in all_results])
            intermediate['aggregated_summary'] = {
                'mean_accuracy': float(np.mean(accs)),
                'std_accuracy': float(np.std(accs)),
                'num_seeds': len(all_results),
                'min_accuracy': float(np.min(accs)),
                'max_accuracy': float(np.max(accs)),
            }
            intermediate['round_mean_accuracy'] = per_round.mean(axis=0).tolist()
            intermediate['round_std_accuracy'] = per_round.std(axis=0).tolist()
        with open(args.output_file, 'w') as f:
            json.dump(intermediate, f, indent=2)
        print(f"  [snapshot] saved {args.output_file} ({len(all_results)}/{args.num_seeds} seeds)", flush=True)

    accs = [r['final_test_accuracy'] for r in all_results]
    losses = [r['final_test_loss'] for r in all_results]
    per_round = np.array([[r['test_accuracy'] for r in res['round_history']] for res in all_results])
    round_mean = per_round.mean(axis=0).tolist()
    round_std = per_round.std(axis=0).tolist()

    aggregated = {
        'config': vars(args),
        'method': args.method,
        'dataset': args.dataset,
        'attack_type': args.attack_type,
        'aggregated_summary': {
            'mean_accuracy': float(np.mean(accs)),
            'std_accuracy': float(np.std(accs)),
            'mean_loss': float(np.mean(losses)),
            'std_loss': float(np.std(losses)),
            'min_accuracy': float(np.min(accs)),
            'max_accuracy': float(np.max(accs)),
            'num_seeds': args.num_seeds,
            'base_seed': args.base_seed,
            'malicious_ids_per_seed': {str(r['seed']): r['malicious_ids'] for r in all_results},
        },
        'round_mean_accuracy': round_mean,
        'round_std_accuracy': round_std,
        'per_seed_results': all_results,
    }

    with open(args.output_file, 'w') as f:
        json.dump(aggregated, f, indent=2)

    print(f"\n=== 汇总 ===")
    print(f"  Method: {args.method}, Dataset: {args.dataset}")
    print(f"  Accuracy: {np.mean(accs)*100:.2f} ± {np.std(accs)*100:.2f}%")
    print(f"  Range: [{min(accs)*100:.2f}%, {max(accs)*100:.2f}%]")
    print(f"  Saved to: {args.output_file}")


if __name__ == '__main__':
    main()
