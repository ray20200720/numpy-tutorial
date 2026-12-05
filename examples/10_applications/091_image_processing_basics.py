"""範例 091：影像處理基礎（以 synthetic RGB 陣列示範灰階轉換、裁切、亮度/對比調整與翻轉）

學習目標：
- 理解數位彩色影像在 NumPy 中的表示法：形狀為 `(H, W, 3)`、型別為 `uint8` (0~255) 的 3D 陣列。
- 學會用矩陣乘法實作 ITU-R BT.601 標準灰階轉換（Luminance 加權公式）。
- 掌握安全調整亮度與對比度時避免 `uint8` 溢位（overflow）的技巧（轉浮點數計算後 `np.clip` 再轉回）。
- 運用切片進行影像裁切（Crop）、水平翻轉、垂直翻轉與 90 度旋轉。

重點觀念：
- `uint8` 直接加減會發生模 256 環繞（wrap-around，例如 `250 + 20 = 14`），做亮度/對比運算前必須先轉為 `float32`/`float64`，最後再用 `np.clip(..., 0, 255).astype(np.uint8)`。
- 影像裁切與翻轉（`img[:, ::-1, :]`）皆為零拷貝視圖操作，效率極高。
"""

import numpy as np


def create_synthetic_rgb(height: int = 8, width: int = 8) -> np.ndarray:
    """建立一張含有漸層與幾何區塊的合成 RGB 影像 (H, W, 3), dtype=uint8。"""
    y, x = np.ogrid[0:height, 0:width]
    r = np.broadcast_to((x / max(width - 1, 1) * 255), (height, width))
    g = np.broadcast_to((y / max(height - 1, 1) * 255), (height, width))
    b = np.full((height, width), 120.0)
    img = np.stack([r, g, b], axis=-1)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def main() -> None:
    print("=== 影像處理基礎（純 NumPy 實作） ===")
    img = create_synthetic_rgb(8, 8)
    print(f"合成 RGB 影像形狀: {img.shape}, dtype={img.dtype}, 像素範圍=[{img.min()}, {img.max()}]")
    print(f"左上角像素 RGB={img[0, 0]}, 右下角像素 RGB={img[-1, -1]}")

    # 1. 灰階轉換：Y = 0.299*R + 0.587*G + 0.114*B
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    gray = np.rint(img @ weights).astype(np.uint8)
    print(f"\n1. 灰階轉換結果形狀: {gray.shape}, 平均值={gray.mean():.1f}")
    print("灰階影像 (8x8):\n", gray)

    # 2. 裁切 (Crop)：取中央 4x4 區域
    crop = img[2:6, 2:6, :]
    print(f"\n2. 中央裁切形狀: {crop.shape}, 共享記憶體={np.shares_memory(img, crop)}")

    # 3. 亮度與對比度調整：new = alpha * (img - 128) + 128 + beta
    alpha, beta = 1.3, 25.0  # 對比度 1.3 倍，亮度 +25
    adjusted = np.clip(np.rint(alpha * (img.astype(np.float32) - 128.0) + 128.0 + beta), 0, 255).astype(np.uint8)
    print(f"\n3. 調整對比({alpha}x)與亮度(+{beta}):")
    print(f"   調整前平均亮度={img.mean():.1f}, 調整後平均亮度={adjusted.mean():.1f}")
    print(f"   調整後像素範圍=[{adjusted.min()}, {adjusted.max()}] (無溢位)")

    # 4. 幾何翻轉與旋轉
    flip_h = img[:, ::-1, :]  # 水平翻轉
    flip_v = img[::-1, :, :]  # 垂直翻轉
    rot90 = np.rot90(img, k=1)  # 逆時針旋轉 90 度
    print("\n4. 幾何變換驗證:")
    print(f"   原圖左上 {img[0, 0]} == 水平翻轉右上 {flip_h[0, -1]}: {np.array_equal(img[0, 0], flip_h[0, -1])}")
    print(f"   原圖左上 {img[0, 0]} == 垂直翻轉左下 {flip_v[-1, 0]}: {np.array_equal(img[0, 0], flip_v[-1, 0])}")
    print(f"   逆時針旋轉 90 度後形狀: {rot90.shape}")


if __name__ == "__main__":
    main()
