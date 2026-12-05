"""範例 023：轉置（.T、transpose、moveaxis）與軸交換（swapaxes）。

學習目標：
- 學會 2D 矩陣轉置 `.T` 與高維陣列的任意軸重排 `transpose`、`moveaxis`、`swapaxes`。
- 理解轉置操作在底層是透過修改 strides 達成，因此回傳的是 view。

重點觀念：
- `.T` 會將所有軸反轉；對於 3D 以上陣列，明確使用 `transpose(axes)` 或 `moveaxis` 更不易出錯。
- 影像與深度學習常見的軸轉換：`(H, W, C)` 與 `(C, H, W)` 可用 `np.moveaxis` 或 `transpose` 輕鬆互換。
"""

import numpy as np


def main() -> None:
    # 1. 2D 矩陣轉置 (.T)
    mat = np.arange(6).reshape(2, 3)
    print("原始 2x3 矩陣：\n", mat)
    print("轉置 mat.T (3x2)：\n", mat.T)
    print(f"轉置是否共用記憶體：{np.shares_memory(mat, mat.T)}\n")

    # 2. 3D 陣列：模擬一張 (H=4, W=5, C=3) 的 RGB 影像
    img_hwc = np.zeros((4, 5, 3), dtype=np.uint8)
    print(f"原始影像形狀 (H, W, C)：{img_hwc.shape}")

    # 使用 transpose 指定新軸順序 (2, 0, 1) -> (C, H, W)
    img_chw = np.transpose(img_hwc, (2, 0, 1))
    print(f"transpose((2, 0, 1))  ：{img_chw.shape}")

    # 使用 moveaxis 將最後一軸 (-1) 移至第 0 軸 -> (C, H, W)
    img_moved = np.moveaxis(img_hwc, -1, 0)
    print(f"moveaxis(-1, 0)       ：{img_moved.shape}\n")

    # 3. swapaxes：只對調指定的兩個軸
    tensor = np.arange(24).reshape(2, 3, 4)
    swapped = np.swapaxes(tensor, 0, 2)
    print(f"原形狀 {tensor.shape} 經 swapaxes(0, 2) 後：{swapped.shape}")


if __name__ == "__main__":
    main()
