"""本地/CI 统一质量门禁：compileall + node --check + pytest。

用法：python scripts/ci_check.py
不依赖 Docker/PostgreSQL/网络；任一环节失败返回非零退出码。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(name: str, cmd: list[str]) -> bool:
    print(f"[ci] {name}: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(f"[ci] FAILED: {name} (exit={result.returncode})")
        return False
    print(f"[ci] OK: {name}")
    return True


def main() -> int:
    steps: list[tuple[str, list[str]]] = [
        ("compileall", [sys.executable, "-m", "compileall", "-q", "app", "start_demo.py", "scripts/ci_check.py"]),
    ]
    node = shutil.which("node")
    if node:
        steps.append(("node --check", [node, "--check", "app/static/app.js"]))
    else:
        print("[ci] SKIP: node 未安装，跳过前端语法检查")
    steps.append(("pytest", [sys.executable, "-m", "pytest", "tests", "-q"]))

    ok = True
    for name, cmd in steps:
        if not run(name, cmd):
            ok = False
            break
    print("[ci] PASS" if ok else "[ci] FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
