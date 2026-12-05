"""範例 060：隨機漫步 (Random Walk) 多路徑向量化模擬與統計

學習目標：
- 利用二維陣列與 `np.cumsum(axis=1)` 一次向量化模擬上千條獨立的一維隨機漫步路徑。
- 統計隨機漫步的最終位置分布、最大偏離距離與首次突破門檻的步數。

重點觀念：
- 每步以相等機率走 `+1` 或 `-1`，經過 `T` 步後最終位置的理論平均為 `0`、理論標準差為 `sqrt(T)`。
- 使用 `np.any` 與 `np.argmax` 搭配布林陣列，可免迴圈找出每條路徑「首次」跨越特定距離的時間點。
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)

    n_walks = 5_000
    n_steps = 400

    # 產生 (n_walks, n_steps) 的隨機步伐：+1 或 -1
    steps = rng.choice(np.array([-1, 1]), size=(n_walks, n_steps))
    # 沿時間軸 (axis=1) 累加得到每條路徑的位置軌跡
    walks = np.cumsum(steps, axis=1)

    final_pos = walks[:, -1]
    print(f"模擬路徑數: {n_walks:,}，每條步數: {n_steps}")
    print(f"最終位置平均  : {final_pos.mean():.3f} (理論 0.0)")
    print(f"最終位置標準差: {final_pos.std():.3f} (理論 sqrt({n_steps}) = {np.sqrt(n_steps):.3f})")
    print(f"全部路徑到達的最遠距離: {np.max(np.abs(walks))}")

    # 統計曾到達距離原點 >= 30 的路徑比例與首次到達步數
    threshold = 30
    hits = np.abs(walks) >= threshold
    ever_hit = np.any(hits, axis=1)
    hit_rate = np.mean(ever_hit) * 100

    # 對有觸及的路徑，argmax 會回傳第一個 True 的索引（+1 轉為第幾步）
    first_hit_steps = np.argmax(hits[ever_hit], axis=1) + 1
    print(f"\n--- 門檻分析 (|位置| >= {threshold}) ---")
    print(f"曾觸及門檻的路徑比例: {hit_rate:.2f}%")
    print(f"首次觸及平均步數    : {first_hit_steps.mean():.1f} 步")
    print(f"最快觸及步數        : {first_hit_steps.min()} 步")


if __name__ == "__main__":
    main()
