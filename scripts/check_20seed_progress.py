"""检查 20-seed 实验进度. 用法: py -3.12 scripts/check_20seed_progress.py"""
import json, os, time
from datetime import datetime

CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results = os.path.join(CWD, 'results')

CONDITIONS = [
    ('Clean',        'multiseed_cifar_clean_20seeds.json',  5,  5),
    ('No Defense',   'multiseed_cifar_nodef_20seeds.json',  20, 20),
    ('Krum',         'multiseed_cifar_krum_20seeds.json',   10, 20),
    ('Trimmed-Mean', 'multiseed_cifar_tmean_20seeds.json',  10, 20),
    ('CC-PRE',       'multiseed_cifar_ccpre_20seeds.json',  20, 20),
]

print(f"=== 20-Seed CIFAR-10 Progress @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
print(f"{'Condition':<14} {'Done':>5} {'Target':>6} {'Mean':>7} {'Std':>7} {'Min':>7} {'Max':>7} {'Updated':<19}")
print("-" * 90)
for name, fn, target, target_label in CONDITIONS:
    p = os.path.join(results, fn)
    if not os.path.exists(p):
        print(f"{name:<14} {'-':>5} {target_label:>6} {'-':>7} {'-':>7} {'-':>7} {'-':>7} (file missing)")
        continue
    try:
        d = json.load(open(p))
    except Exception as e:
        print(f"{name:<14}  [load error: {e}]")
        continue
    accs = [r['final_test_accuracy'] for r in d.get('per_seed_results', [])]
    seeds = [r['seed'] for r in d.get('per_seed_results', [])]
    n = len(accs)
    if n == 0:
        print(f"{name:<14} {n:>5} {target_label:>6} {'-':>7} {'-':>7} {'-':>7} {'-':>7} (empty)")
        continue
    m = sum(accs) / n * 100
    s = (sum((a*100-m)**2 for a in accs) / n) ** 0.5 if n > 1 else 0.0
    mn = min(accs) * 100
    mx = max(accs) * 100
    upd = datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M:%S')
    seeds_str = f"seeds={seeds[0]}..{seeds[-1]}" if len(seeds) > 1 else f"seed={seeds[0]}"
    print(f"{name:<14} {n:>5} {target_label:>6} {m:>6.2f}% {s:>6.2f}% {mn:>6.2f}% {mx:>6.2f}% {upd:<19} ({seeds_str})")
