"""範例 039：位元運算 (`bitwise_and`, `bitwise_or`, `bitwise_xor`, `left_shift`, `right_shift`)

學習目標：
- 掌握 NumPy 整數陣列的逐元素位元邏輯運算與位移運算。
- 學會用位元遮罩（Bitmask）實作權限旗標檢查與奇偶數判斷。

重點觀念：
- 位元運算僅適用於整數或布林陣列，對應運算子為 `&`, `|`, `^`, `~`, `<<`, `>>`。
- 在 NumPy 2.x 中，`np.bitwise_invert`（或 `~`）會將有號整數做二補數反轉，無號整數（`uint8`）則做純位元反轉。
"""

import numpy as np


def main() -> None:
    a = np.array([0b1100, 0b1010], dtype=np.uint8)
    b = np.array([0b1010, 0b0110], dtype=np.uint8)

    print("a (二進位):", [f"{v:04b}" for v in a])
    print("b (二進位):", [f"{v:04b}" for v in b])

    print("\n--- 基本位元運算 ---")
    print("AND (a & b) :", [f"{v:04b}" for v in np.bitwise_and(a, b)])
    print("OR  (a | b) :", [f"{v:04b}" for v in np.bitwise_or(a, b)])
    print("XOR (a ^ b) :", [f"{v:04b}" for v in np.bitwise_xor(a, b)])
    print("左移 1 位   :", np.left_shift(a, 1), "(等同乘以 2)")
    print("右移 1 位   :", np.right_shift(a, 1), "(等同整數除以 2)")

    # 實戰應用：權限旗標（Read=4, Write=2, Exec=1）
    print("\n--- 權限旗標檢查 ---")
    READ, WRITE, EXEC = 0b100, 0b010, 0b001
    user_perms = np.array([READ | WRITE, READ, READ | EXEC, READ | WRITE | EXEC], dtype=np.uint8)

    has_write = (user_perms & WRITE) != 0
    print("使用者權限值:", user_perms)
    print("是否具備寫入權限:", has_write)

    # 批次加上執行權限
    updated_perms = np.bitwise_or(user_perms, EXEC)
    print("全面加上執行權限後:", updated_perms)


if __name__ == "__main__":
    main()
