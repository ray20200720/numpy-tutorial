"""範例 080：多項式擬合、求值、微分與求根 (np.polynomial.Polynomial)

學習目標：
- 使用現代 `np.polynomial.Polynomial` 建立多項式並進行求值、加減乘運算。
- 使用 `Polynomial.fit` 對含雜訊資料進行多項式迴歸，並用 `convert()` 轉回標準係數。
- 使用 `deriv()`、`integ()` 與 `roots()` 進行微積分與求根。

重點觀念：
- NumPy 官方已不建議使用舊版 `np.poly1d` / `np.polyfit`，應全面改用 `np.polynomial.Polynomial`。
- `Polynomial` 的係數順序為**由低次到高次** `[c0, c1, c2]` 代表 `c0 + c1*x + c2*x^2`。
- `Polynomial.fit` 預設會將 `x` 映射到 `[-1, 1]` 區間以提升數值穩定性，呼叫 `.convert()` 可取得原始座標下的係數。
"""

import numpy as np
from numpy.polynomial import Polynomial


def main() -> None:
    # 1. 建立多項式 p(x) = -6 + 11x - 6x^2 + x^3 = (x - 1)(x - 2)(x - 3)
    p = Polynomial([-6.0, 11.0, -6.0, 1.0])
    print("=== 多項式基本操作 ===")
    print("p(x) =", p)
    print("p(0), p(2.5) =", p(0.0), p(2.5))
    print("多項式的根 p.roots() =", np.round(p.roots(), 6))

    # 2. 微分與積分
    dp = p.deriv()
    ip = p.integ(k=5.0)  # 積分常數為 5
    print("\n=== 微分與積分 ===")
    print("一階導數 p'(x)  =", dp)
    print("不定積分 ∫p(x)dx =", ip)
    print("驗證先積分再微分還原 p(x)：", np.allclose(ip.deriv().coef, p.coef))

    # 3. 多項式擬合：真實函數 y = 2.0 - 1.5*x + 0.8*x^2 + 雜訊
    rng = np.random.default_rng(42)
    x = np.linspace(-3.0, 4.0, 40)
    true_poly = Polynomial([2.0, -1.5, 0.8])
    y = true_poly(x) + rng.normal(0.0, 0.4, size=x.size)

    fitted = Polynomial.fit(x, y, deg=2).convert()
    rmse = float(np.sqrt(np.mean((y - fitted(x)) ** 2)))
    print("\n=== 二次多項式擬合 (Polynomial.fit) ===")
    print("真實係數 [c0, c1, c2]：", true_poly.coef)
    print("擬合係數 [c0, c1, c2]：", np.round(fitted.coef, 3))
    print(f"擬合 RMSE = {rmse:.4f}")


if __name__ == "__main__":
    main()
