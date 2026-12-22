
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# ① 读取 .env 文件，把里面的变量加载进环境变量
#    为什么：密钥绝不写死在代码里。.env 已被 .gitignore 排除，不会提交泄露
load_dotenv()

# ② 创建 LLM 客户端
llm = ChatOpenAI(
    api_key=os.getenv("LLM_API_KEY"),           # 从环境变量取 Key
    base_url="https://api.deepseek.com/v1",     # 把 OpenAI 客户端指向 DeepSeek
    model="deepseek-chat",
    temperature=0.2,                             # 越低越"严谨"，越高越"发散"
)

# ③ 构造消息列表：LLM 的输入不是一句话，而是"对话历史"
messages = [
    SystemMessage(content="你是一个简洁的助手，回答不超过三句话。"),
    HumanMessage(content="什么是 RAG？"),
]

# ④ 阻塞式调用：等模型全部生成完，一次性返回
response = llm.invoke(messages)
print(response.content)

# ⑤ 流式调用：模型生成一点就吐出一点
print("\n--- 流式输出 ---")
for chunk in llm.stream(messages):
    print(chunk.content, end="", flush=True)
