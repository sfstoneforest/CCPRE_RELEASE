"""
CC-PRE: Contribution-Conditioned Proxy Re-Encryption
用于联邦学习的贡献条件代理重加密方案
"""

__version__ = "0.2.1"
__author__ = "CC-PRE Authors"

from .crypto.params import setup, Params
from .crypto.pre import (
    keygen, encrypt, decrypt, rekeygen, reencrypt, decrypt_reencrypted,
    PublicKey, SecretKey, Ciphertext, ReEncKey, ReEncCiphertext
)
from .crypto.bulletproofs import (
    generate_range_proof, verify_range_proof,
    generate_norm_bound_proof, verify_norm_bound_proof,
    generate_bit_proof, verify_bit_proof,
)

__all__ = [
    'setup', 'Params',
    'keygen', 'encrypt', 'decrypt', 'rekeygen', 'reencrypt', 'decrypt_reencrypted',
    'PublicKey', 'SecretKey', 'Ciphertext', 'ReEncKey', 'ReEncCiphertext',
    'generate_range_proof', 'verify_range_proof',
    'generate_norm_bound_proof', 'verify_norm_bound_proof',
    'generate_bit_proof', 'verify_bit_proof',
]
