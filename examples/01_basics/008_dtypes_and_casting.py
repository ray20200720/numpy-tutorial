"""範例 008：資料型別（dtype）與轉型（astype）。

學習目標：
- 認識常用數值型別：`int8`、`uint8`、`float32`、`complex128`、`bool`。
- 使用 `astype()` 進行型別轉換，並理解整數溢位（overflow）與截斷風險。

重點觀念：
- `astype()` 一律會建立新的陣列（copy），不會修改原陣列。
- 透過 `np.iinfo()` 與 `np.finfo()` 可查詢各型別的可表示範圍，避免溢位與精度損失。
"""

import numpy as np


def main() -> None:
    # 1. 檢視常見型別的數值範圍
    print("int8 範圍   :", np.iinfo(np.int8).min, "~", np.iinfo(np.int8).max)
    print("uint8 範圍  :", np.iinfo(np.uint8).min, "~", np.iinfo(np.uint8).max)
    print("float32 精度:", np.finfo(np.float32).eps, "\n")

    # 2. 浮點數轉整數：小數部分會直接向零截斷（非四捨五入）
    floats = np.array([1.9, -2.7, 3.1], dtype=np.float64)
    as_int = floats.astype(np.int32)
    print(f"原浮點數：{floats} -> astype(int32)：{as_int}")

    # 3. 轉為布林值：0 為 False，非 0 皆為 True
    nums = np.array([0, 1, -5, 0, 3])
    print(f"原整數  ：{nums} -> astype(bool) ：{nums.astype(bool)}")

    # 4. 複數型別 complex128
    c = np.array([1 + 2j, 3 - 4j], dtype=np.complex128)
    print(f"複數陣列：{c}，實部={c.real}，虛部={c.imag}\n")

    # 5. 溢位警示：超出目標型別範圍時，astype 會以模數環繞 (wrap-around)
    big = np.array([250, 255, 256, 260], dtype=np.int64)
    wrapped = big.astype(np.uint8)
    print(f"原始 int64  ：{big}")
    print(f"轉為 uint8  ：{wrapped}（256 -> 0, 260 -> 4，發生溢位！）")
    print("建議：轉型前先用 np.clip 限制範圍：", np.clip(big, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    main()
