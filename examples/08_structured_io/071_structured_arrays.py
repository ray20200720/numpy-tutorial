"""範例 071：結構化陣列 (Structured Arrays)

學習目標：
- 定義複合資料型別 `np.dtype`，建立類似資料表的結構化陣列。
- 透過欄位名稱存取整欄資料、進行條件篩選與多欄位排序。
- 了解結構化陣列在記憶體連續排列的特性與適用場景。

重點觀念：
- 結構化陣列將不同型別欄位打包進同一筆紀錄（類似 C 的 `struct`）。
- 可直接使用 `arr["欄位名"]` 存取欄位，並使用 `np.sort(arr, order=[...])` 排序。
- 若資料以數值與固定長度字串為主、不需引入 pandas，結構化陣列非常輕量且高效。
"""

import numpy as np


def main() -> None:
    # 1. 定義複合 dtype 並建立結構化陣列
    student_dtype = np.dtype([
        ("name", "U10"),
        ("dept", "U6"),
        ("score", "f8"),
        ("credits", "i4"),
    ])

    students = np.array(
        [
            ("王小明", "CS", 88.5, 18),
            ("林美華", "EE", 94.0, 21),
            ("陳志豪", "CS", 76.0, 15),
            ("張雅婷", "MATH", 94.0, 18),
            ("李冠宇", "EE", 82.5, 20),
        ],
        dtype=student_dtype,
    )

    print("=== 結構化陣列內容 ===")
    print("欄位名稱：", students.dtype.names)
    print("每筆大小 (bytes)：", students.itemsize)
    print(students)

    # 2. 欄位存取與基本統計
    print("\n=== 欄位存取與統計 ===")
    print("所有姓名：", students["name"])
    print(f"平均分數：{students['score'].mean():.2f}")

    # 3. 條件篩選：找出 CS 系或分數 >= 90 的學生
    high_or_cs = students[(students["dept"] == "CS") | (students["score"] >= 90.0)]
    print("\n=== 條件篩選 (CS 系或分數 >= 90) ===")
    for row in high_or_cs:
        print(f"  {row['name']} ({row['dept']}): {row['score']} 分, {row['credits']} 學分")

    # 4. 多欄位排序：先依分數升冪，同分再依學分升冪
    sorted_asc = np.sort(students, order=["score", "credits"])
    print("\n=== 依分數與學分由高到低排序 ===")
    for row in sorted_asc[::-1]:
        print(f"  {row['name']}: {row['score']} 分 ({row['credits']} 學分)")


if __name__ == "__main__":
    main()
