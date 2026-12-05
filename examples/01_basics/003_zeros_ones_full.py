"""範例 003：使用 zeros、ones、full、empty 建立陣列。

學習目標：
- 學會用內建函式快速配置指定形狀與初始值的陣列。
- 了解 `empty` 與 `zeros` 的差異及使用注意事項。

重點觀念：
- `zeros` 與 `ones` 預設資料型別為 `float64`，可透過 `dtype` 參數修改。
- `empty` 不會初始化記憶體內容，僅在確定稍後會覆寫所有元素時使用。
"""

import numpy as np


def main() -> None:
    # 1. np.zeros：建立全為 0 的陣列
    z = np.zeros((2, 3))
    print("np.zeros((2, 3))（預設 float64）：")
    print(z, f"\ndtype={z.dtype}\n")

    # 2. np.ones：建立全為 1 的陣列，並指定 int32
    o = np.ones((2, 4), dtype=np.int32)
    print("np.ones((2, 4), dtype=np.int32)：")
    print(o, f"\ndtype={o.dtype}\n")

    # 3. np.full：建立填滿指定常數的陣列
    f = np.full((3, 3), fill_value=7)
    print("np.full((3, 3), fill_value=7)：")
    print(f, f"\ndtype={f.dtype}\n")

    # 4. np.empty：僅配置記憶體空間，不清空舊內容（值不可預測）
    e = np.empty((2, 2), dtype=np.float64)
    print("np.empty((2, 2))（未初始化，數值為殘留記憶體內容）：")
    print(e)

    # 正確用法：配置後立即填滿資料
    e[:] = 3.14
    print("覆寫後的 empty 陣列：")
    print(e)


if __name__ == "__main__":
    main()
