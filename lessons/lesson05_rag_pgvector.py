"""第 5 课 · 第 1 步：连上数据库。

我们一步一步重建这个 RAG 脚本，每一步都能独立运行、看到结果。
最终会长成完整闭环：检索 -> 拼 prompt -> 生成 -> 记录日志。
"""

# ---- ① 导入标准库 ----
import os          # 读环境变量（.env 里的配置）

# ---- ② 导入第三方库 ----
import psycopg2                    # PostgreSQL 驱动，连 pgvector 靠它
from dotenv import load_dotenv     # 把 .env 文件加载进 os.environ

# ---- ③ 加载配置 ----
load_dotenv()

# 为什么用 .env 而不是把密码写死在代码里？
#   代码要进 Git，密码不能进 Git。.env 写进 .gitignore，
#   本地有、仓库没有，换环境只改这一处。
DB_URL = os.getenv("DATABASE_URL")

# 打印时把密码打码，避免密码出现在日志或截图里
safe_url = DB_URL.replace("eka_dev_pwd", "***")
print(f"配置读取成功: {safe_url}")

# ---- ④ 建立连接 ----
# psycopg2.connect 接收 DSN 字符串：postgresql://用户:密码@主机:端口/库名
conn = psycopg2.connect(DB_URL)

# autocommit=True：每条 SQL 立即生效
# 教学场景图省事；生产里多表写入要关掉，保证成组操作可回滚
conn.autocommit = True

# 游标：执行 SQL 的“手”，所有 execute 都通过它
cur = conn.cursor()

# ---- ⑤ 验证真的连上了 ----
cur.execute("SELECT version()")
print("数据库版本:", cur.fetchone()[0][:40])

# 再验证表存在、看看当前有多少行（lesson5 租户的数据）
cur.execute("SELECT count(*) FROM chunks WHERE tenant_id = 'lesson5'")
count = cur.fetchone()[0]
print(f"lesson5 租户现有 chunk 行数: {count}")

# ---- ⑥ 关闭连接 ----
# 养成习惯：用完就关，否则连接会被耗光（生产里叫“连接泄漏”）
cur.close()
conn.close()
print("\n第 1 步完成：环境打通。")
