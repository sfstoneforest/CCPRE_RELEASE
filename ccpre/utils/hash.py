"""
哈希工具模块
提供各种哈希函数绑定
"""

import hashlib
from typing import Union


def sha256_hash(data: Union[bytes, str]) -> bytes:
    """
    SHA-256 哈希
    
    Args:
        data: 输入数据
        
    Returns:
        32字节哈希值
    """
    if isinstance(data, str):
        data = data.encode('utf-8')
    return hashlib.sha256(data).digest()


def sha512_hash(data: Union[bytes, str]) -> bytes:
    """
    SHA-512 哈希
    
    Args:
        data: 输入数据
        
    Returns:
        64字节哈希值
    """
    if isinstance(data, str):
        data = data.encode('utf-8')
    return hashlib.sha512(data).digest()


def bind_proof_to_ciphertext(proof_data: bytes, ciphertext_component: bytes) -> bytes:
    """
    将范围证明绑定到密文
    
    Args:
        proof_data: 证明数据
        ciphertext_component: 密文组件 (如 C1)
        
    Returns:
        绑定后的哈希值
    """
    combined = proof_data + ciphertext_component
    return sha256_hash(combined)


def derive_key_from_gradient(gradient_bytes: bytes, salt: bytes = b"ccpre_salt") -> bytes:
    """
    从梯度派生密钥
    
    Args:
        gradient_bytes: 梯度的字节表示
        salt: 盐值
        
    Returns:
        派生密钥
    """
    return hashlib.pbkdf2_hmac('sha256', gradient_bytes, salt, 100000)


def hash_gradient_norm(norm: float, round_num: int, client_id: str) -> str:
    """
    生成梯度范数的唯一标识
    
    Args:
        norm: 梯度范数
        round_num: 训练轮次
        client_id: 客户端ID
        
    Returns:
        唯一标识字符串
    """
    data = f"{norm:.6f}_{round_num}_{client_id}"
    return sha256_hash(data).hex()[:16]


if __name__ == "__main__":
    print("哈希工具测试")
    
    test_data = b"test gradient data"
    print(f"SHA-256: {sha256_hash(test_data).hex()}")
    print(f"SHA-512: {sha512_hash(test_data).hex()}")
    
    proof = b"proof_data"
    ciphertext = b"c1_component"
    bound = bind_proof_to_ciphertext(proof, ciphertext)
    print(f"绑定哈希: {bound.hex()}")
