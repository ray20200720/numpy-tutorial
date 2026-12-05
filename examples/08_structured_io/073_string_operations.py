"""範例 073：向量化字串處理 (np.strings)

學習目標：
- 使用 NumPy 2.0 推薦的 `np.strings` 模組對整個字串陣列進行向量化處理。
- 練習大小寫轉換、去除空白、字串取代、切分 (`partition`)、前綴檢查與長度計算。
- 了解 NumPy 2.0 新增的可變長度字串型別 `StringDType` (`dtype="T"`)。

重點觀念：
- NumPy 2.x 推薦使用 `np.strings`（底層為 C ufunc），取代舊版 `np.char`。
- `np.strings.partition` 可向量化切分字串為 `(前段, 分隔符, 後段)` 三個陣列。
- `StringDType` 省去固定寬度 Unicode (`<U...`) 的填充空間浪費，適合長短不一的文字。
"""

import numpy as np
from numpy.dtypes import StringDType


def main() -> None:
    # 1. 使用現代可變長度 StringDType 建立字串陣列
    raw_emails = np.array(
        ["  Alice@Example.COM ", "bob.chen@corp.tw", "  ADMIN@example.com", "guest@test.org "],
        dtype=StringDType(),
    )
    print("=== 原始字串陣列 (StringDType) ===")
    print(raw_emails)

    # 2. 清理空白與統一小寫
    cleaned = np.strings.lower(np.strings.strip(raw_emails))
    print("\n=== strip + lower ===")
    print(cleaned)

    # 3. 取代與長度計算
    masked = np.strings.replace(cleaned, "example.com", "masked.io")
    lengths = np.strings.str_len(cleaned)
    print("\n=== replace 與 str_len ===")
    print("取代網域後：", masked)
    print("各筆字串長度：", lengths)

    # 4. 前綴／後綴檢查與條件篩選
    is_example = np.strings.endswith(cleaned, "@example.com")
    starts_with_a = np.strings.startswith(cleaned, "a")
    print("\n=== startswith / endswith ===")
    print("屬於 example.com：", cleaned[is_example])
    print("以 'a' 開頭     ：", cleaned[starts_with_a])

    # 5. 使用 partition 向量化切分帳號與網域（分隔符同樣使用 StringDType）
    sep = np.array("@", dtype=StringDType())
    users, _, domains = np.strings.partition(cleaned, sep)
    print("\n=== partition 切分帳號與網域 ===")
    for user, domain in zip(users, domains):
        print(f"  帳號: {user:<10} | 網域: {domain}")


if __name__ == "__main__":
    main()
