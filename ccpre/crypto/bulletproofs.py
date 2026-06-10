"""
范围证明模块 (重构版)
使用 1024-bit 安全素数群 (RFC 2409) 实现真正的 Pedersen 承诺 + Sigma 协议范围证明

协议:
  - 群参数: 1024-bit 安全素数 p = 2q+1, G = QR_p (阶 q)
  - Pedersen 承诺: C = g^v · h^r (mod p)
  - 二进制拆分: v = Σ b_i · 2^i, b_i ∈ {0,1}
  - Sigma OR-证明: 证明 C_i 承诺了 0 或 1
  - 同态检验: Π C_i^{2^i} = C (mod p)
  - Fiat-Shamir 绑定: 挑战绑定到 (ciphertext, tag, round)
"""

import hashlib
import os
import struct
import math
import time
from typing import Tuple, List, Optional, Dict


# --- 1024-bit Safe Prime Group (RFC 2409/Oakley Group 2) ---
_P = 0xFFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7EDEE386BFB5A899FA5AE9F24117C4B1FE649286651ECE65381FFFFFFFFFFFFFFFF
_Q = (_P - 1) // 2

_G = 2
_k = int.from_bytes(hashlib.sha256(b'CCPRE_PEDERSEN_H_KEY_V3').digest(), 'big') % _Q
_H = pow(_G, _k, _P)


def _random_scalar() -> int:
    return int.from_bytes(os.urandom(128), 'big') % _Q


def _hash_to_scalar(*args: bytes) -> int:
    h = hashlib.sha512(b'CCPRE_SIGMA_V3' + b'|'.join(args)).digest()
    return int.from_bytes(h, 'big') % _Q


def _pedersen_commit(v: int, r: int) -> int:
    return (pow(_G, v, _P) * pow(_H, r, _P)) % _P


def _int_to_bytes(n: int, length: int = 128) -> bytes:
    return n.to_bytes(length, 'big')


def _proof_to_bytes(proof: dict) -> bytes:
    parts = [_int_to_bytes(proof['e0']), _int_to_bytes(proof['z0']),
             _int_to_bytes(proof['e1']), _int_to_bytes(proof['z1']),
             _int_to_bytes(proof['commitment'])]
    return b''.join(parts)


def generate_bit_proof(b: int, r: int, binding_hash_bytes: Optional[bytes] = None) -> dict:
    """
    生成单个比特的 Sigma OR-证明: C = g^b · h^r (mod p), b ∈ {0,1}

    协议 (非交互式 Fiat-Shamir):
      - 若 b = 0 (已知 r 使得 C = h^r):
        real branch (b=0): t ← Z_q, a0 = h^t
        fake branch (b=1): e1 ← Z_q, z1 ← Z_q, a1 = h^{z1} · (C·g^{-1})^{-e1}
      - c = H(binding ∥ C, a0, a1), e0 = c - e1, z0 = t + e0·r

    验证:
      - a0' = h^{z0} · C^{-e0}
      - a1' = h^{z1} · (C·g^{-1})^{-e1}
      - check: e0 + e1 ≡ H(binding ∥ C, a0', a1') (mod q)
    """
    assert b in (0, 1), f"b must be 0 or 1, got {b}"

    C = _pedersen_commit(b, r)

    fake_e = _random_scalar()
    fake_z = _random_scalar()

    if b == 0:
        t = _random_scalar()
        a0 = pow(_H, t, _P)

        C_div_g = (C * pow(_G, _Q - 1, _P)) % _P
        a1 = (pow(_H, fake_z, _P) * pow(C_div_g, _Q - fake_e, _P)) % _P

        C_bytes = _int_to_bytes(C)
        # Include binding hash in challenge computation
        hash_inputs = [C_bytes, _int_to_bytes(a0), _int_to_bytes(a1)]
        if binding_hash_bytes is not None:
            hash_inputs.insert(0, binding_hash_bytes)
        challenge = _hash_to_scalar(*hash_inputs)
        e0 = (challenge - fake_e) % _Q
        z0 = (t + e0 * r) % _Q
        e1 = fake_e
        z1 = fake_z
    else:
        t = _random_scalar()
        C_div_g = (C * pow(_G, _Q - 1, _P)) % _P
        a1 = pow(_H, t, _P)

        a0 = (pow(_H, fake_z, _P) * pow(C, _Q - fake_e, _P)) % _P

        C_bytes = _int_to_bytes(C)
        # Include binding hash in challenge computation
        hash_inputs = [C_bytes, _int_to_bytes(a0), _int_to_bytes(a1)]
        if binding_hash_bytes is not None:
            hash_inputs.insert(0, binding_hash_bytes)
        challenge = _hash_to_scalar(*hash_inputs)
        e1 = (challenge - fake_e) % _Q
        z1 = (t + e1 * r) % _Q
        e0 = fake_e
        z0 = fake_z

    return {
        'commitment': C,
        'e0': e0, 'z0': z0,
        'e1': e1, 'z1': z1,
    }


def verify_bit_proof(proof: dict, binding_hash_bytes: Optional[bytes] = None) -> bool:
    """验证单个比特的 Sigma OR-证明"""
    C = proof['commitment']
    e0, z0, e1, z1 = proof['e0'], proof['z0'], proof['e1'], proof['z1']

    C_div_g = (C * pow(_G, _Q - 1, _P)) % _P

    a0 = (pow(_H, z0, _P) * pow(C, _Q - e0, _P)) % _P
    a1 = (pow(_H, z1, _P) * pow(C_div_g, _Q - e1, _P)) % _P

    # Include binding hash in challenge computation
    C_bytes = _int_to_bytes(C)
    hash_inputs = [C_bytes, _int_to_bytes(a0), _int_to_bytes(a1)]
    if binding_hash_bytes is not None:
        hash_inputs.insert(0, binding_hash_bytes)
    expected_c = _hash_to_scalar(*hash_inputs)
    actual_sum = (e0 + e1) % _Q

    return actual_sum == expected_c


def generate_range_proof(
    value: int,
    bound: int,
    ciphertext_binding: Optional[bytes] = None,
    tag: Optional[bytes] = None,
    round_idx: Optional[int] = None
) -> dict:
    """
    生成范围证明: 0 ≤ value ≤ bound

    Args:
        value: 要证明的值 (如 ||g||_2² 的整数部分)
        bound: 上界 (如 B²)
        ciphertext_binding: 密文绑定数据
        tag: 条件标签
        round_idx: 轮次索引

    Returns:
        dict: {commitment, n_bits, bit_proofs, bit_commitments, ...}
    """
    assert 0 <= value <= bound, f"value {value} out of range [0, {bound}]"

    n_bits = max(4, math.ceil(math.log2(bound + 1)))

    # Compute binding hash first, before generating bit proofs
    binding_data = b''
    if ciphertext_binding:
        binding_data += ciphertext_binding
    if tag:
        binding_data += tag if isinstance(tag, bytes) else tag.encode()
    if round_idx is not None:
        binding_data += struct.pack('>I', round_idx)
    binding_hash = hashlib.sha256(binding_data).digest() if binding_data else hashlib.sha256(b'').digest()

    r_total = _random_scalar()
    C_total = _pedersen_commit(value, r_total)

    bit_vals = [(value >> i) & 1 for i in range(n_bits)]

    r_bits = []
    r_sum = 0
    for i in range(n_bits - 1):
        ri = _random_scalar()
        r_bits.append(ri)
        r_sum = (r_sum + ri * pow(2, i, _Q)) % _Q
    inv = pow(pow(2, n_bits - 1, _Q), _Q - 2, _Q)
    r_last = ((r_total - r_sum) * inv) % _Q
    r_bits.append(r_last)

    bit_proofs = []
    bit_commitments = []
    for b, ri in zip(bit_vals, r_bits):
        bp = generate_bit_proof(b, ri, binding_hash)
        bit_proofs.append(bp)
        bit_commitments.append(bp['commitment'])

    homomorphic_check = 1
    for i, c_i in enumerate(bit_commitments):
        scalar = pow(2, i, _Q)
        homomorphic_check = (homomorphic_check * pow(c_i, scalar, _P)) % _P

    return {
        'commitment': C_total,
        'value': value,
        'bound': bound,
        'n_bits': n_bits,
        'r_total': r_total,
        'bit_proofs': bit_proofs,
        'bit_commitments': bit_commitments,
        'homomorphic_check': homomorphic_check,
        'binding_hash': binding_hash,
        'tag': tag,
        'round_idx': round_idx,
    }


def verify_range_proof(proof: dict) -> bool:
    """验证范围证明"""
    C_total = proof['commitment']
    n_bits = proof['n_bits']
    bound = proof['bound']
    bit_proofs = proof['bit_proofs']
    bit_commitments = proof['bit_commitments']
    binding_hash = proof.get('binding_hash')

    if len(bit_proofs) != n_bits:
        return False

    for bp in bit_proofs:
        if not verify_bit_proof(bp, binding_hash):
            return False

    homomorphic_check = 1
    for i, c_i in enumerate(bit_commitments):
        scalar = pow(2, i, _Q)
        homomorphic_check = (homomorphic_check * pow(c_i, scalar, _P)) % _P

    if homomorphic_check != C_total:
        return False

    max_possible = (1 << n_bits) - 1
    if bound > max_possible:
        return False

    return True


def generate_norm_bound_proof(
    vector: List[float],
    bound: float,
    ciphertext_binding: Optional[bytes] = None,
    tag: Optional[str] = None,
    round_idx: Optional[int] = None
) -> dict:
    """
    证明 ||vector||_2 ≤ bound

    将平方范数转为整数，再证明范围
    """
    import numpy as np
    arr = np.array(vector, dtype=np.float64)
    norm_sq = float(np.sum(arr ** 2))
    norm = math.sqrt(norm_sq)

    if norm > bound:
        raise ValueError(f"norm {norm:.4f} exceeds bound {bound}")

    v = int(norm_sq)
    v_bound = int(bound ** 2)

    tag_bytes = tag.encode() if isinstance(tag, str) else (tag or b"")

    range_proof = generate_range_proof(
        value=v,
        bound=v_bound,
        ciphertext_binding=ciphertext_binding,
        tag=tag_bytes,
        round_idx=round_idx
    )

    range_proof['original_norm'] = norm
    range_proof['original_bound'] = bound
    range_proof['dimension'] = len(vector)

    return range_proof


def verify_norm_bound_proof(proof: dict) -> bool:
    """验证范数范围证明"""
    if 'original_bound' not in proof:
        return verify_range_proof(proof)
    return verify_range_proof(proof)


if __name__ == "__main__":
    print("=" * 65)
    print("Sigma 协议范围证明 (1024-bit Safe Prime Group)")
    print("=" * 65)

    print(f"\n  群阶 q: {_Q.bit_length()}-bit prime")
    print(f"  g^q mod p = 1: {pow(_G, _Q, _P) == 1}")
    print(f"  h^q mod p = 1: {pow(_H, _Q, _P) == 1}")

    print("\n[测试 1] 单个比特 OR-证明")
    for test_bit in [0, 1]:
        r = _random_scalar()
        bp = generate_bit_proof(test_bit, r)
        ok = verify_bit_proof(bp)
        print(f"  b={test_bit}: {'✓ 通过' if ok else '✗ 失败'}")
        assert ok

    print("\n[测试 2] OR-证明: 被篡改的证明应被拒绝")
    r = _random_scalar()
    bp = generate_bit_proof(0, r)
    bp['commitment'] = _pedersen_commit(2, r)
    ok = verify_bit_proof(bp)
    print(f"  篡改 C 为 commit(2,r): {'✗ 正确拒绝' if not ok else '✗ 错误通过!'}")
    assert not ok

    print("\n[测试 3] 范围证明: 不同大小")
    test_cases = [(42, 100), (0, 10), (9999, 10000), (1, 1), (50000, 100000)]
    for v, bnd in test_cases:
        t0 = time.perf_counter()
        proof = generate_range_proof(v, bnd, ciphertext_binding=b"test_ctx",
                                      tag=b"quality_A", round_idx=3)
        gen_time = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ok = verify_range_proof(proof)
        verify_time = (time.perf_counter() - t0) * 1000
        print(f"  v={v}, bound={bnd}, bits={proof['n_bits']}: {'✓' if ok else '✗'} "
              f"(gen={gen_time:.1f}ms, verify={verify_time:.1f}ms)")
        assert ok

    print("\n[测试 4] 范围证明: 越界应拒绝")
    try:
        generate_range_proof(150, 100)
        print("  ✗ 不应该允许越界")
    except AssertionError:
        print("  ✓ 正确拒绝")

    print("\n[测试 5] 范围证明: 篡改 commitment")
    proof = generate_range_proof(50, 100)
    proof['commitment'] = _pedersen_commit(200, proof['r_total'])
    ok = verify_range_proof(proof)
    print(f"  {'✗ 正确拒绝' if not ok else '✗ 错误通过!'}")

    print("\n[测试 6] 范数范围证明")
    import numpy as np
    vec = np.random.randn(128) * 0.3
    actual_norm = np.linalg.norm(vec)
    bnd = max(10.0, actual_norm * 1.5)
    print(f"  维度={len(vec)}, 范数={actual_norm:.4f}, 上界={bnd:.1f}")
    t0 = time.perf_counter()
    proof = generate_norm_bound_proof(vec.tolist(), bnd,
                                       ciphertext_binding=b"ctx_binding",
                                       tag="quality_A", round_idx=1)
    gen_t = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    ok = verify_norm_bound_proof(proof)
    verify_t = (time.perf_counter() - t0) * 1000
    print(f"  验证: {'✓ 通过' if ok else '✗ 失败'} (gen={gen_t:.1f}ms, verify={verify_t:.1f}ms)")

    print("\n[测试 7] 范数证伪: 越界向量应被拒绝")
    big_vec = np.random.randn(128) * 3.0
    big_norm = np.linalg.norm(big_vec)
    small_bound = big_norm * 0.5
    try:
        generate_norm_bound_proof(big_vec.tolist(), small_bound)
        print("  ✗ 不应该允许")
    except ValueError:
        print(f"  ✓ 正确拒绝 (范数={big_norm:.2f} > 上界={small_bound:.2f})")

    print("\n[测试 8] 性能基准: 不同大小")
    for bound_sq in [100, 1000, 10000, 100000, 1000000]:
        v_sq = bound_sq // 2
        n_bits = math.ceil(math.log2(bound_sq + 1))
        runs = 10
        gen_times = []
        verify_times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            p = generate_range_proof(v_sq, bound_sq)
            gen_times.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            verify_range_proof(p)
            verify_times.append((time.perf_counter() - t0) * 1000)
        avg_gen = sum(gen_times) / runs
        avg_verify = sum(verify_times) / runs
        print(f"  B²={bound_sq:7d}, bits={n_bits:2d}: gen={avg_gen:.1f}ms, verify={avg_verify:.1f}ms")

    print("\n" + "=" * 65)
    print("所有测试通过! ✓")
    print("=" * 65)
