"""範例 084：原地運算 (`+=`, `out=` 參數) 減少暫存記憶體配置與比較效能

學習目標：
- 理解一般算術表達式（如 `a = a + b`）與原地運算（如 `a += b`）在記憶體配置上的差異。
- 學會使用 ufunc 的 `out=` 參數將運算結果直接寫入既有陣列，避免產生大型暫存陣列。
- 透過計時與 `id()` / 位址檢查驗證原地運算的記憶體重用與效能優勢。

重點觀念：
- 連鎖運算如 `y = a * 2 + b * 3` 會在每一步配置暫存陣列；對大型資料而言，記憶體頻寬常是效能瓶頸。
- `a += b`、`np.multiply(a, 2, out=a)` 與 `np.add(a, b, out=a)` 可重複利用既有記憶體緩衝區。
- 原地運算會覆寫原陣列資料，若有其他視圖指向同一記憶體，也會一併被修改，使用時須留意別名（aliasing）問題。
"""

import time
import numpy as np


def main() -> None:
    print("=== 原地運算與暫存記憶體配置 ===")
    n = 2_000_000
    rng = np.random.default_rng(42)
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)

    # 1. 觀察記憶體位址變化
    a = np.ones(5, dtype=np.float64)
    ptr_before = a.__array_interface__["data"][0]
    a = a + 1.0  # 配置新陣列
    ptr_after_new = a.__array_interface__["data"][0]
    a += 1.0  # 原地修改
    ptr_after_inplace = a.__array_interface__["data"][0]

    print(f"原始位址       : {hex(ptr_before)}")
    print(f"a = a + 1.0 後 : {hex(ptr_after_new)} (是否改變: {ptr_before != ptr_after_new})")
    print(f"a += 1.0 後    : {hex(ptr_after_inplace)} (是否相同: {ptr_after_new == ptr_after_inplace})")

    # 2. 效能比較：計算 2 * x + 3 * y + 1
    def run_out_of_place() -> np.ndarray:
        return 2.0 * x + 3.0 * y + 1.0

    buf = np.empty_like(x)
    tmp = np.empty_like(x)

    def run_in_place() -> np.ndarray:
        np.multiply(x, 2.0, out=buf)
        np.multiply(y, 3.0, out=tmp)
        np.add(buf, tmp, out=buf)
        np.add(buf, 1.0, out=buf)
        return buf

    # 先驗證結果一致
    res_new = run_out_of_place()
    res_inp = run_in_place()
    assert np.allclose(res_new, res_inp)

    repeats = 10
    t0 = time.perf_counter()
    for _ in range(repeats):
        run_out_of_place()
    t_new = (time.perf_counter() - t0) / repeats

    t0 = time.perf_counter()
    for _ in range(repeats):
        run_in_place()
    t_inp = (time.perf_counter() - t0) / repeats

    print(f"\n--- 效能比較 (陣列長度 {n:,}, 平均 {repeats} 次) ---")
    print(f"一般運算 (產生暫存陣列): {t_new * 1000:6.2f} ms")
    print(f"原地運算 (重複利用 buf): {t_inp * 1000:6.2f} ms")
    print(f"加速比: {t_new / t_inp:.2f}x")

    # 3. 注意事項：型別轉換陷阱
    print("\n--- 原地運算的型別注意事項 ---")
    ints = np.array([1, 2, 3], dtype=np.int64)
    try:
        ints += 0.5  # 不允許將 float 隱式轉回 int64
    except np.exceptions.DTypePromotionError as exc:
        print(f"int64 陣列執行 `ints += 0.5` 會拋出錯誤: {type(exc).__name__}")
    except TypeError as exc:
        print(f"int64 陣列執行 `ints += 0.5` 會拋出錯誤: {type(exc).__name__}")


if __name__ == "__main__":
    main()
