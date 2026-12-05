"""範例 051：現代亂數生成器 `np.random.default_rng` 與種子重現性 (SeedSequence)

學習目標：
- 掌握 NumPy 現代亂數 API `np.random.default_rng()`，取代舊版全域 `np.random.seed()`。
- 了解如何確保實驗可重現性（Reproducibility），以及透過 `SeedSequence` 與 `spawn` 安全建立多個獨立子亂數串流。

重點觀念：
- 舊版 `np.random.seed()` 會修改全域狀態，在大型專案或多執行緒中容易互相干擾。
- `default_rng()` 預設採用 PCG64 演算法，速度更快、統計品質更佳，且每個 `Generator` 實例狀態獨立。
- 需要多組獨立亂數（如平行模擬）時，應使用 `rng.spawn(n)` 或 `SeedSequence.spawn(n)`，而非手動將種子 `+1`。
"""

import numpy as np


def main() -> None:
    # 1. 固定種子以確保結果完全可重現
    rng1 = np.random.default_rng(seed=2026)
    rng2 = np.random.default_rng(seed=2026)

    sample1 = rng1.random(4)
    sample2 = rng2.random(4)
    print("rng1 產生:", np.round(sample1, 5))
    print("rng2 產生:", np.round(sample2, 5))
    print("兩者是否完全相同:", np.array_equal(sample1, sample2))
    print("底層 BitGenerator:", type(rng1.bit_generator).__name__)

    # 2. 使用 SeedSequence 與 spawn 建立多個彼此統計獨立的子生成器
    print("\n--- SeedSequence 與獨立子串流 (spawn) ---")
    ss = np.random.SeedSequence(12345)
    child_seeds = ss.spawn(3)
    workers = [np.random.default_rng(s) for s in child_seeds]

    for i, w in enumerate(workers, start=1):
        print(f"Worker {i} 亂數:", np.round(w.random(3), 4))

    # NumPy 1.25+ / 2.x 也可以直接從既有 Generator 呼叫 spawn
    sub_a, sub_b = rng1.spawn(2)
    print("\n直接由 rng1.spawn(2) 衍生:")
    print("sub_a:", sub_a.integers(1, 100, size=4))
    print("sub_b:", sub_b.integers(1, 100, size=4))


if __name__ == "__main__":
    main()
