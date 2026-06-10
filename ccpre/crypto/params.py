"""
密码学参数模块
使用 py_ecc 库实现 BN128 配对曲线参数设置 (优化版本)
"""

import hashlib
import os
from dataclasses import dataclass
from typing import Tuple

from py_ecc.optimized_bn128 import (
    G1, G2,
    add as g1_add,
    multiply as g1_mul,
    pairing,
    curve_order,
    Z1
)
from py_ecc.fields import optimized_bn128_FQ as FQ
from py_ecc.fields import optimized_bn128_FQ2 as FQ2


@dataclass
class Params:
    """
    CC-PRE 公开参数
    
    Attributes:
        g: G1 群生成元
        order: 群阶
    """
    g: Tuple[FQ, FQ, FQ]
    order: int
    
    @property
    def g1(self):
        return self.g


def setup(security_param: int = 128) -> Params:
    """
    生成系统公开参数
    
    Args:
        security_param: 安全参数 (默认 128 位)
        
    Returns:
        Params: 包含配对参数的对象
    """
    params = Params(
        g=G1,
        order=curve_order
    )
    
    return params


def random_scalar(params: Params) -> int:
    """
    生成随机标量 (在 Z_p 中)
    
    Args:
        params: 系统参数
        
    Returns:
        随机整数
    """
    order = params.order
    while True:
        r = int.from_bytes(os.urandom(32), 'big')
        if r < order and r > 0:
            return r


def g1_mul_scalar(point: Tuple[FQ, FQ, FQ], scalar: int) -> Tuple[FQ, FQ, FQ]:
    """
    G1 点乘标量
    
    Args:
        point: G1 群元素
        scalar: 标量
        
    Returns:
        G1 群元素
    """
    return g1_mul(point, scalar)


def g1_add_points(p1: Tuple[FQ, FQ, FQ], p2: Tuple[FQ, FQ, FQ]) -> Tuple[FQ, FQ, FQ]:
    """
    G1 点加法
    
    Args:
        p1: G1 群元素
        p2: G1 群元素
        
    Returns:
        G1 群元素
    """
    return g1_add(p1, p2)


def compute_pairing(g1_point: Tuple[FQ, FQ, FQ], g2_point: Tuple[FQ2, FQ2, FQ2]) -> object:
    """
    计算配对 e(g1, g2)
    
    Args:
        g1_point: G1 群元素
        g2_point: G2 群元素
        
    Returns:
        GT 群元素
    """
    return pairing(g2_point, g1_point)


def hash_to_g1(data: bytes) -> Tuple[FQ, FQ, FQ]:
    """
    将数据哈希到 G1 群
    
    Args:
        data: 待哈希的数据
        
    Returns:
        G1 群元素
    """
    h = hashlib.sha256(data).digest()
    scalar = int.from_bytes(h, 'big')
    scalar = scalar % curve_order
    if scalar == 0:
        scalar = 1
    return g1_mul(G1, scalar)


def hash_gt_to_bytes(gt_element) -> bytes:
    """
    将 GT 群元素哈希为字节串
    
    Args:
        gt_element: GT 群元素
        
    Returns:
        字节串
    """
    data = str(gt_element).encode()
    return hashlib.sha256(data).digest()


def g1_to_bytes(point: Tuple[FQ, FQ, FQ]) -> bytes:
    """
    将 G1 点序列化为字节
    
    Args:
        point: G1 群元素
        
    Returns:
        字节串
    """
    if point == Z1:
        return b'\x00' * 64
    
    x = int(point[0]).to_bytes(32, 'big')
    y = int(point[1]).to_bytes(32, 'big')
    return x + y


def bytes_to_g1(data: bytes) -> Tuple[FQ, FQ, FQ]:
    """
    从字节反序列化为 G1 点
    
    Args:
        data: 字节串
        
    Returns:
        G1 群元素
    """
    if data == b'\x00' * 64:
        return Z1
    
    x = int.from_bytes(data[:32], 'big')
    y = int.from_bytes(data[32:64], 'big')
    
    return (FQ(x), FQ(y), FQ(1))


if __name__ == "__main__":
    print("=" * 50)
    print("密码学参数模块测试 (py_ecc optimized)")
    print("=" * 50)
    
    params = setup()
    print(f"\n[OK] 参数生成完成")
    print(f"  - G1 生成元: {str(params.g)[:50]}...")
    print(f"  - 群阶: {params.order}")
    
    print("\n[测试] G1 标量乘法...")
    r = random_scalar(params)
    P = g1_mul_scalar(params.g, r)
    print(f"  - 随机标量 r: {r}")
    print(f"  - r * G: {str(P)[:50]}...")
    
    print("\n[测试] 配对运算...")
    a = random_scalar(params)
    P_a = g1_mul_scalar(params.g, a)
    e_ab = compute_pairing(P_a, G2)
    print(f"  - e(a*G, G2) 计算完成")
    
    print("\n[测试] 哈希到 G1...")
    H = hash_to_g1(b"test_tag")
    print(f"  - H1('test_tag'): {str(H)[:50]}...")
    
    print("\n" + "=" * 50)
    print("测试完成!")
    print("=" * 50)
