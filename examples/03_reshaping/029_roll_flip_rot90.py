"""範例 029：陣列翻轉、旋轉與循環位移（flip、fliplr、flipud、rot90、roll）。

學習目標：
- 使用 `flip`、`fliplr`、`flipud` 進行軸向翻轉。
- 使用 `rot90` 將矩陣逆時針（或順時針）旋轉 90 度的倍數。
- 使用 `roll` 進行元素循環位移（circular shift）。

重點觀念：
- `flip` 與 `rot90` 回傳的是 **view**，不額外複製資料。
- `roll` 會將超出尾端的元素繞回開頭（回傳新陣列），在訊號處理與時間序列位移時很常用。
"""

import numpy as np


def main() -> None:
    mat = np.arange(1, 10).reshape(3, 3)
    print("原始 3x3 矩陣：\n", mat, "\n")

    # 1. 翻轉：上下翻轉 (flipud / axis=0)、左右翻轉 (fliplr / axis=1)
    print("上下翻轉 np.flipud(mat)：\n", np.flipud(mat))
    print("左右翻轉 np.fliplr(mat)：\n", np.fliplr(mat))
    print("全軸翻轉 np.flip(mat)  ：\n", np.flip(mat), "\n")

    # 2. 旋轉：rot90 預設逆時針旋轉 90 度（k=-1 為順時針 90 度）
    print("逆時針旋轉 90 度 np.rot90(mat, k=1)：\n", np.rot90(mat, k=1))
    print("順時針旋轉 90 度 np.rot90(mat, k=-1)：\n", np.rot90(mat, k=-1), "\n")

    # 3. 循環位移：np.roll
    v = np.array([10, 20, 30, 40, 50])
    print("原始 1D 陣列       ：", v)
    print("向右滾動 2 格 roll :", np.roll(v, shift=2))
    print("向左滾動 1 格 roll :", np.roll(v, shift=-1))
    print("\n2D 矩陣沿 axis=1 向右滾動 1 欄：\n", np.roll(mat, shift=1, axis=1))


if __name__ == "__main__":
    main()
