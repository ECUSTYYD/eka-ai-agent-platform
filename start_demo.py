"""一键启动面试演示控制台。

用法：
  python start_demo.py            # SQLite；有 LLM Key 时优先真实 LLM，BGE 可用时用语义向量
  python start_demo.py --local    # 强制零外部依赖：无 LLM + hash 向量
  python start_demo.py --port 8000 --no-browser
"""

from __future__ import annotations

import argparse
import os
import threading
import time
import webbrowser

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 EKA 面试演示控制台")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--local", action="store_true", help="无 LLM、无 BGE 模型的完全本地模式")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    os.environ["APP_DB_BACKEND"] = "sqlite"
    os.environ["AUTO_SEED_DEMO"] = "true"
    if args.local:
        os.environ["LLM_API_KEY"] = ""
        # 指向不存在的目录，强制 embedding.py 使用 hash-ngram
        os.environ["EMBEDDING_MODEL_PATH"] = "./models/__demo_missing_bge__"

    url = f"http://{args.host}:{args.port}/"
    print("\n" + "=" * 62)
    print("  EKA AI Agent Platform · 面试演示控制台")
    print(f"  地址: {url}")
    print("  数据: SQLite（无需 Docker / PostgreSQL）")
    print(f"  引擎: {'local_demo + hash-ngram（零外部依赖）' if args.local else '按 .env 配置自动选择'}")
    print("  API 文档: /docs")
    print("=" * 62 + "\n")

    if not args.no_browser:
        def open_browser():
            time.sleep(2.0)
            webbrowser.open(url)

        threading.Thread(target=open_browser, daemon=True).start()

    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
