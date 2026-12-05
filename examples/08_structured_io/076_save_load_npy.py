"""範例 076：二進位格式儲存與讀取 (np.save, np.load)

學習目標：
- 使用 `np.save` 將 NumPy 陣列以 `.npy` 二進位格式寫入磁碟。
- 使用 `np.load` 完整還原陣列的數值、形狀與資料型別 (`dtype`)。
- 了解 `allow_pickle=False` 的安全預設值與使用暫存目錄的良好習慣。

重點觀念：
- `.npy` 是 NumPy 原生二進位格式，讀寫速度遠快於純文字 CSV，且無浮點精度損失。
- 傳入檔名若未含 `.npy`，`np.save` 會自動補上副檔名。
- `np.load` 預設 `allow_pickle=False`，可避免載入不信任檔案時觸發任意程式碼執行風險。
"""

from pathlib import Path
import tempfile
import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((100, 50)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_path = Path(tmp_dir) / "model_weights.npy"

        # 1. 儲存為 .npy 檔案
        np.save(file_path, weights)
        size_kb = file_path.stat().st_size / 1024
        print("=== 儲存 .npy 檔案 ===")
        print(f"原始陣列：shape={weights.shape}, dtype={weights.dtype}")
        print(f"檔案大小：{size_kb:.2f} KB")

        # 2. 讀取並驗證完全一致
        loaded = np.load(file_path, allow_pickle=False)
        print("\n=== 讀取與驗證 ===")
        print(f"讀取陣列：shape={loaded.shape}, dtype={loaded.dtype}")
        print("數值與型別完全相同：", np.array_equal(weights, loaded) and weights.dtype == loaded.dtype)

        # 3. 支援任意維度與結構化陣列
        tensor_3d = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
        tensor_path = Path(tmp_dir) / "tensor.npy"
        np.save(tensor_path, tensor_3d)
        loaded_3d = np.load(tensor_path, allow_pickle=False)
        print("3D 陣列還原驗證：", np.array_equal(tensor_3d, loaded_3d))


if __name__ == "__main__":
    main()
