"""範例 055：洗牌與隨機排列 (`shuffle`, `permutation`, `permuted`, Train/Test 切分)

學習目標：
- 區分 `rng.shuffle`（原地打亂）、`rng.permutation`（回傳新陣列）與 `rng.permuted`（可沿指定軸獨立打亂每列/每欄）。
- 實作機器學習資料集的隨機 Train / Test 切分（確保特徵 X 與標籤 y 同步打亂）。

重點觀念：
- `rng.shuffle(a)` 會直接修改原陣列並回傳 `None`；若不想破壞原資料請使用 `rng.permutation(a)`。
- 對二維陣列，`shuffle` 與 `permutation` 僅打亂第 0 軸（整列順序）；若要「每列內部各自獨立洗牌」，需使用 `rng.permuted(a, axis=1)`。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. shuffle (原地) vs permutation (回傳新陣列)
    cards = np.array(["A", "2", "3", "4", "5", "6"])
    perm_cards = rng.permutation(cards)
    print("原牌組:", cards)
    print("permutation 回傳新牌組:", perm_cards)

    rng.shuffle(cards)
    print("shuffle 原地打亂後    :", cards)

    # 2. permuted：沿指定軸對每一列獨立洗牌
    print("\n--- permuted 沿 axis=1 獨立打亂每列 ---")
    grid = np.tile(np.arange(1, 6), (3, 1))
    print("原始矩陣:\n", grid)
    print("每列獨立打亂:\n", rng.permuted(grid, axis=1))

    # 3. 實戰：Train / Test 資料切分（80% 訓練、20% 測試）
    print("\n--- 隨機 Train / Test 切分 (80/20) ---")
    n_samples = 10
    X = np.arange(n_samples * 2).reshape(n_samples, 2)
    y = np.arange(n_samples)

    # 用 permutation(n_samples) 產生打亂後的索引，同步重排 X 與 y
    shuffled_idx = rng.permutation(n_samples)
    split = int(n_samples * 0.8)
    train_idx, test_idx = shuffled_idx[:split], shuffled_idx[split:]

    print("Train 索引:", train_idx, "| y_train:", y[train_idx])
    print("Test  索引:", test_idx, " | y_test :", y[test_idx])
    print("X_test 形狀:", X[test_idx].shape)


if __name__ == "__main__":
    main()
