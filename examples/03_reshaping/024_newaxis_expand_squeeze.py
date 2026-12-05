"""範例 024：增減維度（np.newaxis、expand_dims、squeeze）。

學習目標：
- 使用 `np.newaxis`（或 `None`）與 `np.expand_dims` 插入長度為 1 的新軸。
- 使用 `np.squeeze` 移除長度為 1 的多餘維度。

重點觀念：
- 增加長度為 1 的維度常用于廣播（broadcasting），例如將 1D 向量轉為列向量 `(1, N)` 或行向量 `(N, 1)`。
- 呼叫 `np.squeeze(arr, axis=...)` 時明確指定 `axis`，可避免在 batch size 剛好為 1 時意外壓縮掉 batch 維度。
"""

import numpy as np


def main() -> None:
    v = np.array([10, 20, 30])
    print(f"原始 1D 向量：{v}，shape={v.shape}\n")

    # 1. 使用 np.newaxis 插入新軸
    row_vec = v[np.newaxis, :]  # 形狀 (1, 3)
    col_vec = v[:, np.newaxis]  # 形狀 (3, 1)
    print(f"v[np.newaxis, :] -> shape={row_vec.shape}\n{row_vec}")
    print(f"v[:, np.newaxis] -> shape={col_vec.shape}\n{col_vec}\n")

    # 2. 使用 np.expand_dims 在指定軸插入維度（支援一次傳入多個軸）
    exp0 = np.expand_dims(v, axis=0)
    exp_multi = np.expand_dims(v, axis=(0, 2))
    print(f"expand_dims(v, axis=0)      -> shape={exp0.shape}")
    print(f"expand_dims(v, axis=(0, 2)) -> shape={exp_multi.shape}\n")

    # 3. 使用 np.squeeze 移除長度為 1 的維度
    squeezed_all = np.squeeze(exp_multi)
    squeezed_axis2 = np.squeeze(exp_multi, axis=2)
    print(f"squeeze(exp_multi)          -> shape={squeezed_all.shape}")
    print(f"squeeze(exp_multi, axis=2)  -> shape={squeezed_axis2.shape}")


if __name__ == "__main__":
    main()
