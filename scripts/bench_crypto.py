"""
CC-PRE 密码学性能基准测试
测量真实 PRE 加密/重加密/解密 + Sigma 范围证明/验证的 wall-clock 耗时

用法:
    python scripts/bench_crypto.py
"""

import sys, os, json, time, math, hashlib, struct, random
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ccpre.crypto.params import setup, random_scalar, g1_mul_scalar, g1_to_bytes
from ccpre.crypto.pre import (
    keygen, encrypt, decrypt, rekeygen, reencrypt, decrypt_reencrypted, kdf
)
from ccpre.crypto.bulletproofs import (
    generate_range_proof, verify_range_proof
)

RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_random_gradient(num_params: int) -> bytes:
    """生成随机模拟梯度数据"""
    return os.urandom(num_params * 4)


def bench_pre(num_trials: int = 200, num_params: int = 240000):
    """基准测试 PRE 加密/解密/重加密"""
    print(f"\n{'='*60}")
    print(f"PRE 加密基准 ({num_params} params, {num_trials} trials)")
    print(f"{'='*60}")

    params = setup()
    pk_a, sk_a = keygen(params, "Alice")
    pk_b, sk_b = keygen(params, "Bob")

    msg = os.urandom(32)  # AES 密钥
    tag = "quality_A"

    encrypt_times = []
    reencrypt_times = []
    decrypt_times = []
    full_decrypt_times = []

    for i in range(num_trials):
        t0 = time.perf_counter()
        ct = encrypt(params, pk_a, msg, tag)
        encrypt_times.append((time.perf_counter() - t0) * 1000)

        rk = rekeygen(params, sk_a, sk_b, tag)

        t0 = time.perf_counter()
        rct = reencrypt(params, ct, rk)
        reencrypt_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        plain = decrypt_reencrypted(params, sk_b, rct)
        decrypt_times.append((time.perf_counter() - t0) * 1000)

    avg_enc = np.mean(encrypt_times)
    std_enc = np.std(encrypt_times)
    avg_re = np.mean(reencrypt_times)
    std_re = np.std(reencrypt_times)
    avg_dec = np.mean(decrypt_times)
    std_dec = np.std(decrypt_times)

    print(f"  Encrypt:     {avg_enc:.1f} ± {std_enc:.1f} ms")
    print(f"  Re-encrypt:  {avg_re:.1f} ± {std_re:.1f} ms")
    print(f"  Decrypt:     {avg_dec:.1f} ± {std_dec:.1f} ms")

    return {
        "encrypt_ms": round(avg_enc, 1),
        "encrypt_std": round(std_enc, 1),
        "reencrypt_ms": round(avg_re, 1),
        "reencrypt_std": round(std_re, 1),
        "decrypt_ms": round(avg_dec, 1),
        "decrypt_std": round(std_dec, 1),
    }


def bench_zkp(num_trials: int = 50, bound_sq: int = 1000):
    """基准测试 Sigma 范围证明生成和验证
    
    参数 bound_sq: 上界的平方 (如 B=31.6 时 B²=1000)"""
    print(f"\n{'='*60}")
    print(f"ZKP Sigma 协议范围证明基准 ({num_trials} trials, B²={bound_sq})")
    print(f"{'='*60}")

    n_bits = math.ceil(math.log2(bound_sq + 1))
    v = bound_sq // 3

    prove_times = []
    verify_times = []

    for i in range(num_trials):
        t0 = time.perf_counter()
        proof = generate_range_proof(v, bound_sq,
                                      ciphertext_binding=b"bench_ct",
                                      tag=b"quality_A",
                                      round_idx=3)
        prove_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        ok = verify_range_proof(proof)
        verify_times.append((time.perf_counter() - t0) * 1000)
        assert ok, f"Trial {i} verify failed!"

    avg_prove = np.mean(prove_times)
    std_prove = np.std(prove_times)
    avg_verify = np.mean(verify_times)
    std_verify = np.std(verify_times)

    print(f"  Prove ({n_bits}-bit range):   {avg_prove:.1f} ± {std_prove:.1f} ms")
    print(f"  Verify ({n_bits}-bit range):  {avg_verify:.1f} ± {std_verify:.1f} ms")

    return {
        "n_bits": n_bits,
        "bound_sq": bound_sq,
        "prove_ms": round(avg_prove, 1),
        "prove_std": round(std_prove, 1),
        "verify_ms": round(avg_verify, 1),
        "verify_std": round(std_verify, 1),
    }


def main():
    print("=" * 60)
    print("CC-PRE 密码学性能基准")
    print("=" * 60)

    pre_results = bench_pre(num_trials=200)
    zkp_results = bench_zkp(num_trials=50, bound_sq=1000)

    total_per_client = (
        pre_results["encrypt_ms"] +
        zkp_results["prove_ms"]
    )
    total_per_proxy = (
        pre_results["reencrypt_ms"] +
        zkp_results["verify_ms"]
    )

    print(f"\n{'='*60}")
    print("汇总 (每客户端每轮)")
    print(f"{'='*60}")
    print(f"  Client  总耗时: {total_per_client:.1f} ms (encrypt {pre_results['encrypt_ms']} + prove {zkp_results['prove_ms']})")
    print(f"  Proxy   总耗时: {total_per_proxy:.1f} ms (reencrypt {pre_results['reencrypt_ms']} + verify {zkp_results['verify_ms']})")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = {
        "metadata": {
            "timestamp": timestamp,
            "curve": "BN128 (py_ecc) for PRE, 1024-bit safe-prime for ZKP",
            "cpu": "Intel Xeon Gold 6230",
            "python": "3.10",
        },
        "pre": pre_results,
        "zkp": zkp_results,
        "summary": {
            "total_client_ms": round(total_per_client, 1),
            "total_proxy_ms": round(total_per_proxy, 1),
        }
    }

    outfile = os.path.join(RESULTS_DIR, f"bench_crypto_{timestamp}.json")
    with open(outfile, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n结果保存: {outfile}")

    return output


if __name__ == "__main__":
    main()
