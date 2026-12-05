"""範例 100：康威生命遊戲 (Conway's Game of Life) 向量化實作（展示 Glider 演化與 ASCII 輸出）

學習目標：
- 用純 NumPy 向量化實作康威生命遊戲的狀態演化規則，完全不需逐格巢狀迴圈。
- 學會利用 `np.roll` 實作週期性邊界（環面 Torus）的八鄰居計數。
- 觀察經典圖樣「滑翔機（Glider）」經過 4 個世代後向右下移動一格的週期性位移現象。

重點觀念：
- 康威生命遊戲規則：
  1. 活細胞若周圍有 2 或 3 個活鄰居則存活，否則死亡（孤獨或過度擁擠）。
  2. 死細胞若周圍恰好有 3 個活鄰居則復活（繁殖）。
- 這兩條規則可合併為一行布林運算：`next_board = (neighbors == 3) | (board & (neighbors == 2))`。
- 透過對 8 個方向呼叫 `np.roll` 並相加，即可一次算出整個棋盤每個格子的活鄰居數量。
"""

import numpy as np


def step_life(board: np.ndarray) -> np.ndarray:
    """使用 np.roll 計算八鄰居數量並推進一個世代（週期性邊界）。"""
    neighbors = (
        np.roll(board, 1, axis=0)
        + np.roll(board, -1, axis=0)
        + np.roll(board, 1, axis=1)
        + np.roll(board, -1, axis=1)
        + np.roll(np.roll(board, 1, axis=0), 1, axis=1)
        + np.roll(np.roll(board, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(board, -1, axis=0), 1, axis=1)
        + np.roll(np.roll(board, -1, axis=0), -1, axis=1)
    )
    return ((neighbors == 3) | ((board == 1) & (neighbors == 2))).astype(np.uint8)


def render_ascii(board: np.ndarray) -> str:
    """將二值棋盤渲染為易讀的 ASCII 網格。"""
    border = "+" + "-" * (board.shape[1] * 2) + "+"
    lines = [border]
    for row in board:
        cells = "".join("■ " if cell else "· " for cell in row)
        lines.append(f"|{cells}|")
    lines.append(border)
    return "\n".join(lines)


def main() -> None:
    print("=== 康威生命遊戲 (Conway's Game of Life) - 向量化 Glider 演化 ===")
    board = np.zeros((8, 10), dtype=np.uint8)

    # 在左上角放置經典的 Glider（滑翔機）圖樣
    glider = np.array(
        [
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
        ],
        dtype=np.uint8,
    )
    board[1:4, 1:4] = glider

    initial_center = np.argwhere(board == 1).mean(axis=0)
    show_gens = {0, 2, 4, 8}

    for gen in range(9):
        if gen in show_gens:
            center = np.argwhere(board == 1).mean(axis=0)
            print(f"\n世代 {gen} (活細胞數={int(board.sum())}, 質心=({center[0]:.1f}, {center[1]:.1f})):")
            print(render_ascii(board))
        if gen < 8:
            board = step_life(board)

    final_center = np.argwhere(board == 1).mean(axis=0)
    shift = final_center - initial_center
    print(f"\n驗證：經過 8 個世代（2 個完整週期），Glider 質心精確位移了 ({shift[0]:.1f}, {shift[1]:.1f}) 格！")


if __name__ == "__main__":
    main()
