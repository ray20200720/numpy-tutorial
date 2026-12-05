"""範例 020：進階索引取值、修改與數值截斷（take、put、clip）。

學習目標：
- 使用 `np.take` 沿指定軸以索引取值，並了解邊界處理模式 `mode`。
- 使用 `np.put` 依展平索引原地寫入新值。
- 使用 `np.clip` 將數值限制在上下界範圍內。

重點觀念：
- `np.take` 與 `np.put` 支援 `mode='wrap'`（循環）與 `mode='clip'`（截斷至邊界），避免越界錯誤。
- `np.clip` 廣泛應用於影像像素限制（0~255）與梯度裁剪（gradient clipping）。
"""

import numpy as np


def main() -> None:
    arr = np.array([10, 20, 30, 40, 50])
    print("原始陣列：", arr)

    # 1. np.take：依索引取值，並支援越界模式
    print("take([0, 2, 4])               :", np.take(arr, [0, 2, 4]))
    print("take([0, 5, 7], mode='wrap')  :", np.take(arr, [0, 5, 7], mode="wrap"))
    print("take([-2, 2, 9], mode='clip') :", np.take(arr, [-2, 2, 9], mode="clip"), "\n")

    # 沿指定軸取二維陣列的特定欄
    mat = np.arange(1, 10).reshape(3, 3)
    print("3x3 矩陣：\n", mat)
    print("np.take(mat, [0, 2], axis=1)（取第 0 與第 2 欄）：\n",
          np.take(mat, [0, 2], axis=1), "\n")

    # 2. np.put：依展平索引原地修改元素
    target = arr.copy()
    np.put(target, [1, 3], [200, 400])
    print("np.put 修改索引 1, 3 後：", target, "\n")

    # 3. np.clip：將所有元素限制在 [min, max] 區間內
    raw_pixels = np.array([-30, 0, 128, 255, 310])
    clipped = np.clip(raw_pixels, 0, 255)
    print(f"原始數值：{raw_pixels}")
    print(f"clip 到 [0, 255] 後：{clipped}")


if __name__ == "__main__":
    main()
