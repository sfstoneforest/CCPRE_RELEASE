"""N=20 多 seed CIFAR-10 实验 master runner
设计要点:
  - 强制使用 Python 3.12 + CUDA
  - 复用现有 5-seed 结果 (--resume 自动续跑 seed 5..19)
  - 每完成 1 颗 seed 立即保存 JSON 快照, 可随时中断
  - 串行跑 5 个条件, 避免 1 卡 GPU 资源争用
  - 后台运行, 不阻塞

预计时间 (Quadro T2000 + CIFAR10CNN, 10 rounds, 5 local epochs):
  - clean:     ~30 min/seed
  - no_def:    ~30 min/seed
  - krum:      ~30 min/seed
  - tmean:     ~30 min/seed
  - ccpre:     ~36 min/seed (多 crypto 开销)
  - 总计 (20 seeds) ~ 10-12 小时 / 条件, 5 条件串行 ~ 52-60 小时

使用方法:
  # 跑全部 5 个条件, 续跑到 20 颗种子
  py -3.12 scripts/run_all_cifar_20seeds.py
  # 跑单个条件
  py -3.12 scripts/run_all_cifar_20seeds.py ccpre
"""

import subprocess
import sys
import os
import time
import json
from datetime import datetime

CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 强制 Python 3.12
PYTHON = r'py -3.12'
# 用 python -c 的方式确认 (因为 subprocess 不支持 py -3.12, 需要分两步)
PYTHON_EXEC = sys.executable

CONDITIONS = [
    {
        'name': 'clean',
        'method': 'fedavg',
        'attack_type': 'none',
        'num_malicious': 0,
        'output': 'results/multiseed_cifar_clean_20seeds.json',
        'extra': [],
    },
    {
        'name': 'no_defense',
        'method': 'fedavg',
        'attack_type': 'label_flip',
        'num_malicious': 2,
        'output': 'results/multiseed_cifar_nodef_20seeds.json',
        'extra': [],
    },
    {
        'name': 'krum',
        'method': 'krum',
        'attack_type': 'label_flip',
        'num_malicious': 2,
        'output': 'results/multiseed_cifar_krum_20seeds.json',
        'extra': ['--num-byzantine', '2'],
    },
    {
        'name': 'trimmed_mean',
        'method': 'trimmed_mean',
        'attack_type': 'label_flip',
        'num_malicious': 2,
        'output': 'results/multiseed_cifar_tmean_20seeds.json',
        'extra': ['--trim-ratio', '0.2'],
    },
    {
        'name': 'ccpre',
        'method': 'ccpre',
        'attack_type': 'label_flip',
        'num_malicious': 2,
        'output': 'results/multiseed_cifar_ccpre_20seeds.json',
        'extra': ['--warmup-rounds', '2', '--defense-type', 'hybrid', '--detection-method', 'hybrid'],
    },
]

NUM_SEEDS = 20
BASE_SEED = 42
NUM_ROUNDS = 10
LOG_DIR = os.path.join(CWD, 'results', 'logs')
os.makedirs(LOG_DIR, exist_ok=True)


def migrate_5seed_to_20seed():
    """If a 5-seed result file exists, copy it as the 20-seed starting point."""
    pairs = [
        ('multiseed_cifar_clean_5seeds.json',     'multiseed_cifar_clean_20seeds.json'),
        ('multiseed_cifar_nodef_5seeds.json',     'multiseed_cifar_nodef_20seeds.json'),
        ('multiseed_cifar_krum_5seeds.json',      'multiseed_cifar_krum_20seeds.json'),
        ('multiseed_cifar_tmean_5seeds.json',     'multiseed_cifar_tmean_20seeds.json'),
        ('multiseed_cifar_ccpre_5seeds.json',     'multiseed_cifar_ccpre_20seeds.json'),
    ]
    for old, new in pairs:
        old_p = os.path.join(CWD, 'results', old)
        new_p = os.path.join(CWD, 'results', new)
        if os.path.exists(new_p):
            # already has 20-seed file (maybe started earlier)
            with open(new_p) as f:
                d = json.load(f)
            n = len(d.get('per_seed_results', []))
            if n >= 5:
                print(f"  [migrate] {new} already has {n} seeds, skipping copy", flush=True)
                continue
        if os.path.exists(old_p) and not os.path.exists(new_p):
            with open(old_p) as f:
                d = json.load(f)
            # Update config to reflect 20-seed target
            if 'config' in d:
                d['config']['num_seeds'] = NUM_SEEDS
                d['config']['output_file'] = f'results/{new}'
            with open(new_p, 'w') as f:
                json.dump(d, f, indent=2)
            n = len(d.get('per_seed_results', []))
            print(f"  [migrate] copied {old} -> {new} ({n} seeds baseline)", flush=True)


def run_one(cond):
    log_path = os.path.join(LOG_DIR, f"cifar20_{cond['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    cmd = [
        PYTHON_EXEC, 'scripts/train_baselines.py',
        '--dataset', 'CIFAR10',
        '--num-clients', '5',
        '--num-rounds', str(NUM_ROUNDS),
        '--local-epochs', '5',
        '--batch-size', '32',
        '--lr', '0.01',
        '--alpha', '0.5',
        '--method', cond['method'],
        '--attack-type', cond['attack_type'],
        '--num-malicious', str(cond['num_malicious']),
        '--num-seeds', str(NUM_SEEDS),
        '--base-seed', str(BASE_SEED),
        '--output-file', cond['output'],
        '--device', 'cuda',
        '--resume',
    ] + cond['extra']

    # Check how many seeds already done
    out_path = os.path.join(CWD, cond['output'])
    n_done = 0
    if os.path.exists(out_path):
        try:
            with open(out_path) as f:
                d = json.load(f)
            n_done = len(d.get('per_seed_results', []))
        except Exception:
            pass

    print(f"\n[{datetime.now().isoformat()}] Starting {cond['name']} -> {cond['output']}", flush=True)
    print(f"  Already done: {n_done}/{NUM_SEEDS} seeds", flush=True)
    print(f"  CMD: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, 'w') as logf:
        proc = subprocess.run(cmd, cwd=CWD, stdout=logf, stderr=subprocess.STDOUT)
    elapsed = time.time() - t0
    print(f"  done in {elapsed/60:.1f} min, exit={proc.returncode}, log={log_path}", flush=True)
    if proc.returncode != 0:
        print(f"  [WARN] Non-zero exit. Last 30 lines of log:")
        with open(log_path) as f:
            lines = f.readlines()
        for line in lines[-30:]:
            print(f"    {line.rstrip()}")
    return proc.returncode == 0


if __name__ == '__main__':
    # Optional: migrate 5-seed to 20-seed as starting point
    if '--no-migrate' not in sys.argv:
        print("\n[migrate] copying 5-seed results as 20-seed baseline if needed...", flush=True)
        migrate_5seed_to_20seed()

    only = None
    for arg in sys.argv[1:]:
        if arg in [c['name'] for c in CONDITIONS]:
            only = arg
        elif arg == '--no-migrate':
            continue
    for cond in CONDITIONS:
        if only and only != cond['name']:
            continue
        ok = run_one(cond)
        if not ok:
            print(f"[ERROR] {cond['name']} failed, aborting master run", flush=True)
            sys.exit(1)
    print("\nAll requested conditions finished.", flush=True)
