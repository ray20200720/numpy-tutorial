"""範例 021：使用 reshape 與自動推算維度 -1。

學習目標：
- 使用 `reshape()` 在不改變元素總數的前提下轉換陣列形狀。
- 學會用 `-1` 讓 NumPy 自動推算未知維度的大小，並了解 `order='C'` 與 `order='F'`。

重點觀念：
- 變形前後的總元素數量（`size`）必須完全一致；`-1` 在同一次 `reshape` 中最多只能出現一次。
- 在記憶體連續的情況下，`reshape` 會盡量回傳 **view** 而非 copy。
"""

import numpy as np


def main() -> None:
    arr = np.arange(1, 13)  # 共 12 個元素
    print("原始 1D 陣列：", arr, "\n")

    # 1. 基本 reshape：轉為 3x4 矩陣
    mat_3x4 = arr.reshape(3, 4)
    print("reshape(3, 4)：\n", mat_3x4)
    print(f"是否與原陣列共用記憶體：{np.shares_memory(arr, mat_3x4)}\n")

    # 2. 使用 -1 自動推算維度
    mat_auto_col = arr.reshape(4, -1)   # 自動推算為 (4, 3)
    mat_auto_row = arr.reshape(-1, 2)   # 自動推算為 (6, 2)
    mat_3d = arr.reshape(2, 2, -1)      # 自動推算為 (2, 2, 3)

    print(f"reshape(4, -1)    -> shape={mat_auto_col.shape}")
    print(f"reshape(-1, 2)    -> shape={mat_auto_row.shape}")
    print(f"reshape(2, 2, -1) -> shape={mat_3d.shape}\n")

    # 3. 常見技巧：reshape(-1, 1) 將 1D 向量轉為 2D 行向量（特徵矩陣格式）
    col_vec = arr[:4].reshape(-1, 1)
    print(f"轉為 2D 行向量 reshape(-1, 1)（shape={col_vec.shape}）：\n{col_vec}\n")

    # 4. 比較 C-order（列優先，預設）與 F-order（欄優先）
    print("order='C'（列優先）：\n", np.arange(6).reshape(2, 3, order="C"))
    print("order='F'（欄優先）：\n", np.arange(6).reshape(2, 3, order="F"))


if __name__ == "__main__":
    main()
