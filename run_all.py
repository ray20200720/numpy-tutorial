"""執行並驗證 NumPy 100 個學習範例的工具腳本。

使用方式：
    uv run python run_all.py                # 執行全部 100 個範例並顯示摘要
    uv run python run_all.py --chapter 01   # 只執行第 01 章
    uv run python run_all.py --number 42    # 執行第 042 號範例並顯示完整輸出
    uv run python run_all.py --verbose      # 執行全部並顯示每個範例輸出
    uv run python run_all.py --strict       # 將 Python/NumPy 警告視為錯誤
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXAMPLES_DIR = Path(__file__).parent / "examples"


def discover_examples(chapter: str | None = None, number: int | None = None) -> list[Path]:
    """探索並排序符合條件的範例檔案。"""
    files = sorted(EXAMPLES_DIR.glob("*/*.py"))
    if chapter is not None:
        prefix = chapter.zfill(2)
        files = [f for f in files if f.parent.name.startswith(f"{prefix}_")]
    if number is not None:
        num_prefix = f"{number:03d}_"
        files = [f for f in files if f.name.startswith(num_prefix)]
    return files


def run_example(path: Path, strict: bool = False) -> tuple[bool, float, str, str]:
    """以獨立子程序執行單一範例。"""
    cmd = [sys.executable]
    if strict:
        cmd.extend(["-W", "error"])
    cmd.append(str(path))

    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    return proc.returncode == 0, elapsed, proc.stdout, proc.stderr


def main() -> int:
    parser = argparse.ArgumentParser(description="執行 NumPy 100 個學習範例")
    parser.add_argument("--chapter", type=str, help="指定章節編號 (例如: 01, 07, 10)")
    parser.add_argument("--number", type=int, help="指定單一範例編號 (例如: 1, 42, 100)")
    parser.add_argument("--verbose", "-v", action="store_true", help="顯示每個範例的標準輸出")
    parser.add_argument("--strict", action="store_true", help="將警告視為錯誤 (-W error)")
    args = parser.parse_args()

    files = discover_examples(chapter=args.chapter, number=args.number)
    if not files:
        print("找不到符合條件的範例檔案。")
        return 1

    show_output = args.verbose or (args.number is not None)
    passed = 0
    failed: list[tuple[Path, str]] = []
    total_start = time.perf_counter()

    for idx, path in enumerate(files, start=1):
        rel = path.relative_to(EXAMPLES_DIR.parent)
        ok, elapsed, stdout, stderr = run_example(path, strict=args.strict)
        status = "PASS" if ok else "FAIL"
        print(f"[{idx:3d}/{len(files):3d}] {status} ({elapsed:5.2f}s) {rel}")

        if ok:
            passed += 1
            if show_output and stdout:
                print("-" * 60)
                print(stdout.rstrip())
                print("-" * 60)
            if stderr:
                print(f"  [stderr] {stderr.strip()}")
        else:
            failed.append((rel, stderr or stdout))
            print(f"  [ERROR]\n{stderr or stdout}")

    total_elapsed = time.perf_counter() - total_start
    print("=" * 60)
    print(f"執行完成：{passed}/{len(files)} 通過，失敗 {len(failed)} 個，總耗時 {total_elapsed:.2f}s")

    if failed:
        print("\n失敗清單：")
        for rel, _ in failed:
            print(f"  - {rel}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
