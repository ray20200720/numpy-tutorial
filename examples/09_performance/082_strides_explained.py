"""範例 082：深入理解 `strides` (步長) 與轉置/切片的零拷貝底層原理

學習目標：
- 理解 `ndarray.strides` 的定義：沿著每個軸前進一格所需跳過的位元組數（bytes）。
- 學會用 `np.shares_memory` 驗證切片、步進切片、轉置、反轉皆為零拷貝視圖（view）。
- 掌握如何根據索引與 `strides` 計算元素在底層一維緩衝區中的位元組偏移量。

重點觀念：
- NumPy 陣列底層是一塊連續的一維位元組記憶體，加上 `shape`、`strides` 與 `dtype` 等中繼資料。
- 轉置只是交換 `strides` 的順序；跳步切片只是將對應軸的 stride 乘上步長；反轉切片則使用負的 stride。
- 因為不需搬移底層資料，這些操作皆為 O(1) 時間與零額外記憶體配置。
"""

import numpy as np


def main() -> None:
    print("=== 深入理解 strides 與零拷貝原理 ===")
    arr = np.arange(12, dtype=np.int64).reshape(3, 4)
    print(f"原始陣列 (shape={arr.shape}, itemsize={arr.itemsize} bytes):\n{arr}")
    print(f"原始 strides: {arr.strides}")
    print("解釋：往下移動一列需跳過 4 * 8 = 32 bytes；往右移動一欄需跳過 1 * 8 = 8 bytes。")

    # 手動驗證位元組偏移量公式：offset = i * strides[0] + j * strides[1]
    i, j = 2, 3
    offset_bytes = i * arr.strides[0] + j * arr.strides[1]
    raw_bytes = arr.tobytes()
    val_from_bytes = np.frombuffer(raw_bytes, dtype=np.int64, count=1, offset=offset_bytes)[0]
    print(f"\n位置 ({i}, {j}) 的偏移量 = {offset_bytes} bytes -> 讀出值: {val_from_bytes} (arr[2, 3] = {arr[i, j]})")

    print("\n--- 各種零拷貝視圖操作的 strides 變化 ---")
    views = {
        "轉置 arr.T": arr.T,
        "隔列隔欄切片 arr[::2, ::2]": arr[::2, ::2],
        "列反轉 arr[::-1, :]": arr[::-1, :],
        "欄反轉 arr[:, ::-1]": arr[:, ::-1],
        "子矩陣 arr[1:, 1:3]": arr[1:, 1:3],
    }

    for name, v in views.items():
        shared = np.shares_memory(arr, v)
        print(f"  {name:<26s} | shape={str(v.shape):<8s} | strides={str(v.strides):<12s} | 共享記憶體={shared}")

    print("\n--- 驗證視圖修改會同步影響原陣列 ---")
    sub = arr[::2, ::2]
    sub[0, 0] = 999
    print("修改 sub[0, 0] = 999 後，原陣列 arr[0, 0] 變為:", arr[0, 0])

    print("\n--- 何時會發生複製 (copy)？ ---")
    fancy = arr[[0, 2], :]  # 花式索引會產生新陣列
    print(f"花式索引 arr[[0, 2], :] 共享記憶體={np.shares_memory(arr, fancy)} (會配置新記憶體)")


if __name__ == "__main__":
    main()
