"""範例 009：Python List 與 NumPy 陣列的效能與記憶體比較。

學習目標：
- 使用 `time.perf_counter()` 實測向量化運算與 Python 迴圈的速度差距。
- 使用 `sys.getsizeof()` 與 `nbytes` 比較兩者的記憶體開銷。

重點觀念：
- Python list 存放的是指向獨立物件的指標陣列，每個整數都帶有額外物件標頭。
- NumPy 以連續記憶體存放同質原始型別，並以 C 語言底層迴圈執行向量化計算，大幅減少開銷。
"""

import sys
import time
import numpy as np


def main() -> None:
    n = 200_000
    py_list = list(range(n))
    np_arr = np.arange(n, dtype=np.int64)

    # 1. 記憶體佔用比較
    # Python list 本體只含指標，還需加上每個 int 物件的大小
    list_mem = sys.getsizeof(py_list) + sum(sys.getsizeof(x) for x in py_list)
    numpy_mem = np_arr.nbytes

    print(f"資料筆數：{n:,}")
    print(f"Python list 總記憶體：{list_mem / 1024 / 1024:.2f} MB")
    print(f"NumPy ndarray 記憶體：{numpy_mem / 1024 / 1024:.2f} MB")
    print(f"記憶體節省倍數      ：約 {list_mem / numpy_mem:.1f} 倍\n")

    # 2. 運算速度比較：將每個元素平方後加 1
    t0 = time.perf_counter()
    py_res = [x * x + 1 for x in py_list]
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    np_res = np_arr * np_arr + 1
    t3 = time.perf_counter()

    py_ms = (t1 - t0) * 1000
    np_ms = (t3 - t2) * 1000
    print(f"Python list 串列生成式：{py_ms:.3f} ms（前 3 筆：{py_res[:3]}）")
    print(f"NumPy 向量化運算      ：{np_ms:.3f} ms（前 3 筆：{np_res[:3].tolist()}）")
    print(f"速度提升倍數          ：約 {py_ms / max(np_ms, 1e-9):.1f} 倍")


if __name__ == "__main__":
    main()
