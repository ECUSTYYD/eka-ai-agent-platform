"""MCP（Model Context Protocol）接入：内置工具以独立服务形式暴露，Agent 通过协议调用。

演示两个关键点：
1. 同样的能力（安全计算、时间），既可以内置 @tool（Function Call），
   也可以通过 MCP Server 暴露、由 Agent 经协议发现并调用 —— 体现"工具与模型解耦"。
2. MCP Server 是独立 stdio 进程，可替换、可复用、可跨语言，不随主应用生命周期绑定。
"""
