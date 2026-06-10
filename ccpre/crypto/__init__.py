"""
密码学模块
使用 py_ecc 实现代理重加密 + 1024-bit safe-prime group 范围证明
"""

from .params import setup, Params, random_scalar, g1_mul_scalar, hash_to_g1
from .pre import (
    keygen, encrypt, decrypt, rekeygen, reencrypt, decrypt_reencrypted,
    PublicKey, SecretKey, Ciphertext, ReEncKey, ReEncCiphertext
)
from .bulletproofs import (
    generate_range_proof, verify_range_proof,
    generate_norm_bound_proof, verify_norm_bound_proof,
    generate_bit_proof, verify_bit_proof,
)

__all__ = [
    'setup', 'Params', 'random_scalar', 'g1_mul_scalar', 'hash_to_g1',
    'keygen', 'encrypt', 'decrypt', 'rekeygen', 'reencrypt', 'decrypt_reencrypted',
    'PublicKey', 'SecretKey', 'Ciphertext', 'ReEncKey', 'ReEncCiphertext',
    'generate_range_proof', 'verify_range_proof',
    'generate_norm_bound_proof', 'verify_norm_bound_proof',
    'generate_bit_proof', 'verify_bit_proof',
]
