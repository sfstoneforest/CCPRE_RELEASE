# CC-PRE: Contribution-Conditioned Proxy Re-Encryption for Secure Federated Learning

## Project Structure

```
CCPRE_RELEASE/
├── ccpre/                          # Core library
│   ├── crypto/                     # Cryptography module
│   │   ├── pre.py                  # Proxy Re-Encryption (BBS98, BN128 curve)
│   │   ├── bulletproofs.py         # Zero-Knowledge Range Proofs (Sigma protocol)
│   │   └── params.py               # Cryptographic parameters & helpers
│   ├── fl/                         # Federated Learning module
│   │   ├── server.py               # FL Server (aggregation, evaluation)
│   │   ├── client.py               # FL Client (local SGD training)
│   │   ├── defense.py              # Hybrid defense filter (L2-norm + accuracy-delta + per-class + safety cap)
│   │   ├── aggregation.py          # Aggregation: FedAvg, Krum, Trimmed-Mean
│   │   ├── attack.py               # Attack generation: label-flipping, gradient scaling
│   │   ├── data.py                 # Data loading (Non-IID Dirichlet splits)
│   │   └── models.py               # CNN architectures (MNIST, CIFAR-10)
│   └── utils/
│       └── hash.py                 # Hash utilities
├── scripts/
│   ├── train_baselines.py          # ★ Main entry: multi-method + multi-seed experiments
│   ├── run_all_cifar_20seeds.py    # Batch runner for 20-seed CIFAR-10 experiments
│   ├── bench_crypto.py             # Cryptographic micro-benchmarks
│   ├── check_20seed_progress.py    # Progress checker for ongoing experiments
│   └── gpu_train.py                # GPU training utilities
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

Dependencies: `torch>=2.0`, `torchvision>=0.15`, `py_ecc>=6.0`, `numpy>=1.24`, `scipy>=1.10`, `tqdm`, `matplotlib`, `pyyaml`

### 2. Run a Single Experiment
```bash
# CC-PRE defense, CIFAR-10, label-flip, 5 seeds
python scripts/train_baselines.py \
    --dataset CIFAR10 \
    --method ccpre \
    --attack-type label_flip \
    --num-clients 5 --num-malicious 2 \
    --num-rounds 10 --local-epochs 5 \
    --num-seeds 5 --base-seed 42 \
    --output-file results/test_ccpre.json
```

### 3. Supported Methods & Attacks

| Method       | Flag              | Description                       |
|-------------|-------------------|-----------------------------------|
| FedAvg      | `--method fedavg` | Vanilla FL (no defense)           |
| Krum        | `--method krum`   | Byzantine-robust (Blanchard 2017) |
| Trimmed Mean| `--method trimmed_mean` | Byzantine-robust (Yin 2018) |
| CC-PRE      | `--method ccpre`  | Our defense (hybrid filter)       |

| Attack       | Flag                        |
|-------------|------------------------------|
| No attack   | `--attack-type none`         |
| Label flip  | `--attack-type label_flip`   |

### 4. Run Full 20-Seed Experiment
```bash
# All 5 conditions sequentially (clean → no_def → krum → tmean → ccpre)
python scripts/run_all_cifar_20seeds.py

# Or single condition
python scripts/run_all_cifar_20seeds.py ccpre
```

Supports resume: re-run to continue from last completed seed.

### 5. Crypto Benchmarks
```bash
python scripts/bench_crypto.py
```
Measures: Encrypt, Re-encrypt, Decrypt, ZKP Prove, ZKP Verify timings.

## Defense Mechanism (CC-PRE)

The hybrid defense has four conjunctive stages:

1. **L2-norm Percentile Thresholding** — 95th percentile of historical norms, 3.5× MAD threshold
2. **Accuracy-Delta Analysis** — Tentative model evaluation, reject if Δacc < -0.03
3. **Per-Class Accuracy Analysis** — Distinguish label-flip (uniform degradation) from Non-IID skew
4. **Safety Cap** — 50% rejection rate cap to prevent catastrophic over-filtering

## Cryptographic Components

- **Proxy Re-Encryption**: BBS98 unidirectional PRE over BN128 Type-3 pairing curve (`py_ecc`)
- **Zero-Knowledge Proofs**: Sigma-protocol range proofs (Pedersen commitments + OR-proofs + Fiat-Shamir)
- **Binding**: SHA-256 based proof-ciphertext binding prevents replay attacks

## Paper

This code accompanies the paper:
*"Contribution-Conditioned Proxy Re-Encryption for Secure and Flexible Federated Learning"*

## License

[To be determined]
