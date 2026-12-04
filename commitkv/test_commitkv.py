"""CommitKV 核心算法的合成数据验证。

不用真实模型，只用合成 attention 权重 + value 向量，验证三件事：
1. 删除效应 deletion_effect 正确捕捉 attention 权重（高权重的 page 效应更大）。
2. classify_lifecycle 能区分 completion(high→low) 与 dormant(low→low)。
3. joint_validation 贪心联合校验正确。
"""

import numpy as np
from commitkv import deletion_effect, classify_lifecycle, joint_validation


def test_deletion_effect():
    """删除高 attention 的 page 应该比低 attention 的 page 效应更大。"""
    rng = np.random.RandomState(0)
    N, D, W = 12, 8, 4
    V = rng.randn(N, D)
    # 每个 query 的 attention：page0(tokens 0-3) 0.4 权重，page1(tokens 4-7) 0.1
    A = np.zeros((W, N))
    A[:, 0:4] = 0.4 / 4
    A[:, 4:8] = 0.1 / 4
    A[:, 8:12] = 0.5 / 4
    d_high = deletion_effect(A, V, np.arange(0, 4))
    d_low = deletion_effect(A, V, np.arange(4, 8))
    print(f"  D(高attention page)= {d_high:.4f}  D(低attention page)= {d_low:.4f}")
    assert d_high > d_low, "删除高 attention page 的效应应更大"
    print("  [PASS] deletion_effect 正确")


def test_classify_lifecycle():
    """20 页：4 completion + 14 dormant + 2 still_active，分类应准确。"""
    d_pre = np.array([0.5, 0.5, 0.001, 0.001, 0.5, 0.5, 0.001, 0.001])
    d_post = np.array([0.001, 0.001, 0.001, 0.001, 0.5, 0.5, 0.5, 0.5])
    # 期望：前2 completion(high->low)，中间4 dormant(low->low)，后2 still_active(high->high)
    # 但为了 percentile 干净（high 组占比 <25%），用更大集合，见下。
    states = classify_lifecycle(d_pre, d_post)
    print(f"  states = {states}")

    # 更干净的构造：20 页，high 组只占 20%
    d_pre = np.concatenate([
        np.full(2, 0.5),   # completion: high pre
        np.full(14, 0.001),# dormant / newly_active: low pre
        np.full(2, 0.5),   # still_active: high pre
        np.full(2, 0.001), # newly_active: low pre
    ])
    d_post = np.concatenate([
        np.full(2, 0.001), # completion: low post
        np.full(14, 0.001),# dormant: low post
        np.full(2, 0.5),   # still_active: high post
        np.full(2, 0.5),   # newly_active: high post
    ])
    states = classify_lifecycle(d_pre, d_post)
    expected = (['completion'] * 2 + ['dormant'] * 14
                + ['still_active'] * 2 + ['newly_active'] * 2)
    print(f"  20页 states 计数: { {s: states.count(s) for s in set(states)} }")
    assert states == expected, f"\n实际: {states}\n期望: {expected}"
    print("  [PASS] classify_lifecycle 正确区分 completion / dormant / still_active / newly_active")


def test_joint_validation():
    d_post = np.array([0.008, 0.009, 0.002])
    d_pre = np.array([0.3, 0.1, 0.05])
    accepted = joint_validation(d_post, d_pre, tau_joint=0.01)
    print(f"  accepted = {accepted} (期望 [2, 0])")
    assert accepted == [2, 0], accepted
    print("  [PASS] joint_validation 正确")


if __name__ == "__main__":
    test_deletion_effect()
    test_classify_lifecycle()
    test_joint_validation()
    print("\n全部通过 [PASS]")
