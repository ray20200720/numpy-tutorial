"""範例 013：三維陣列索引與省略號（...）的用法。

學習目標：
- 理解三維陣列 `(depth, row, col)` 的軸向與索引方式。
- 使用省略號 `...`（`Ellipsis`）簡化高維陣列的切片寫法。

重點觀念：
- 省略號 `...` 會自動補齊所需數量的 `:`，讓高維程式碼更具可讀性與彈性。
- 在同一個索引表達式中，最多只能出現一個 `...`。
"""

import numpy as np


def main() -> None:
    # 建立形狀為 (2, 3, 4) 的三維陣列：2 個 3x4 矩陣
    tensor = np.arange(24).reshape(2, 3, 4)
    print(f"3D 陣列形狀：{tensor.shape}")
    print(tensor, "\n")

    # 1. 存取特定元素：第 1 個矩陣、第 2 列、第 3 欄
    print(f"tensor[1, 2, 3] = {tensor[1, 2, 3]}\n")

    # 2. 使用省略號取所有矩陣的最後一欄：等價於 tensor[:, :, -1]
    last_col = tensor[..., -1]
    print("tensor[..., -1]（等價於 tensor[:, :, -1]）：")
    print(last_col, f"shape={last_col.shape}\n")

    # 3. 使用省略號取第 0 個矩陣：等價於 tensor[0, :, :]
    first_block = tensor[0, ...]
    print("tensor[0, ...]（等價於 tensor[0, :, :]）：")
    print(first_block, f"shape={first_block.shape}\n")

    # 4. 驗證省略號與顯式冒號完全等價
    print("tensor[..., 0] 與 tensor[:, :, 0] 是否完全相同：",
          np.array_equal(tensor[..., 0], tensor[:, :, 0]))

    # 5. 高維陣列實務：對任意維度陣列取最後一軸的前 2 個元素
    arr_4d = np.arange(2 * 2 * 2 * 4).reshape(2, 2, 2, 4)
    sliced_4d = arr_4d[..., :2]
    print(f"\n4D 陣列 {arr_4d.shape} 經 arr_4d[..., :2] 後形狀：{sliced_4d.shape}")


if __name__ == "__main__":
    main()
