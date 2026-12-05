"""範例 025：陣列串接（concatenate）與堆疊（stack）的差異。

學習目標：
- 使用 `np.concatenate` 沿「既有軸」串接多個陣列。
- 使用 `np.stack` 沿「新建軸」堆疊多個同形狀陣列。

重點觀念：
- `concatenate` 不會改變維度數（ndim 不變），除了串接軸之外，其餘軸長度必須一致。
- `stack` 會新增一個維度（ndim + 1），所有輸入陣列的形狀必須完全相同。
"""

import numpy as np


def main() -> None:
    a = np.array([[1, 2], [3, 4]])
    b = np.array([[5, 6], [7, 8]])
    print(f"陣列 a (shape={a.shape})：\n{a}")
    print(f"陣列 b (shape={b.shape})：\n{b}\n")

    # 1. np.concatenate：沿既有軸串接，維度維持 2D
    cat_axis0 = np.concatenate([a, b], axis=0)
    cat_axis1 = np.concatenate([a, b], axis=1)
    print(f"concatenate(axis=0) -> shape={cat_axis0.shape}（垂直串接）：\n{cat_axis0}")
    print(f"concatenate(axis=1) -> shape={cat_axis1.shape}（水平串接）：\n{cat_axis1}\n")

    # 2. np.stack：新增一個軸進行堆疊，2D -> 3D
    stk_axis0 = np.stack([a, b], axis=0)
    stk_axis2 = np.stack([a, b], axis=2)
    print(f"stack(axis=0) -> shape={stk_axis0.shape}：\n{stk_axis0}")
    print(f"stack(axis=2) -> shape={stk_axis2.shape}：\n{stk_axis2}")


if __name__ == "__main__":
    main()
