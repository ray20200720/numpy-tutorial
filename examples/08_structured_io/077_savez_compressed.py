"""範例 077：多陣列打包與壓縮 (np.savez, np.savez_compressed)

學習目標：
- 使用 `np.savez` 將多個具名陣列打包進單一 `.npz` 檔案。
- 使用 `np.savez_compressed` 進行 ZIP 壓縮，並比較不同資料型態的壓縮率。
- 以 `with np.load(...) as data:` 上下文管理器安全讀取特定陣列。

重點觀念：
- `.npz` 本質上是包含多個 `.npy` 的 ZIP 封存檔，讀取時採延遲載入（存取鍵名才讀入記憶體）。
- 稀疏或重複值多的陣列使用 `savez_compressed` 可大幅節省空間；高熵隨機浮點數則壓縮有限。
- 使用 `with` 管理 `NpzFile` 可確保底層檔案句柄即時關閉。
"""

from pathlib import Path
import tempfile
import numpy as np


def main() -> None:
    rng = np.random.default_rng(7)
    # 準備三個不同特性的陣列
    sparse_mask = (rng.random((500, 500)) > 0.95).astype(np.uint8)  # 95% 為 0，高度可壓縮
    labels = np.repeat(np.arange(10, dtype=np.int32), 5000)         # 大量重複值
    features = rng.standard_normal((500, 50)).astype(np.float32)    # 隨機浮點數

    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_npz = Path(tmp_dir) / "dataset_raw.npz"
        comp_npz = Path(tmp_dir) / "dataset_compressed.npz"

        # 1. 未壓縮 vs 壓縮打包
        np.savez(raw_npz, mask=sparse_mask, labels=labels, features=features)
        np.savez_compressed(comp_npz, mask=sparse_mask, labels=labels, features=features)

        raw_kb = raw_npz.stat().st_size / 1024
        comp_kb = comp_npz.stat().st_size / 1024
        ratio = (1.0 - comp_kb / raw_kb) * 100

        print("=== .npz 檔案大小比較 ===")
        print(f"np.savez            : {raw_kb:7.2f} KB")
        print(f"np.savez_compressed : {comp_kb:7.2f} KB（節省 {ratio:.1f}% 空間）")

        # 2. 使用 with 上下文管理器讀取並驗證
        with np.load(comp_npz, allow_pickle=False) as archive:
            print("\n=== 封存檔內容 ===")
            print("包含的鍵名：", archive.files)
            print("mask 驗證：", np.array_equal(archive["mask"], sparse_mask))
            print("labels 驗證：", np.array_equal(archive["labels"], labels))
            print("features 驗證：", np.array_equal(archive["features"], features))


if __name__ == "__main__":
    main()
