"""Agent 工具集（Agent 的"手和脚"）。

核心认知（面试高频）：
  LLM 本身只能输出文字，不能查资料、不能算数、不能看时间。
  工具就是暴露给模型的、可被调用的 Python 函数。
  模型负责"决定调哪个工具、传什么参数"，你的代码负责"真正执行"，
  执行结果再喂回模型 —— 这就是 Function Calling 协议的分工。

一个工具 = 一个普通函数 + @tool 装饰器 + 一份高质量 docstring。
  - @tool 把函数注册成 LangChain 工具（自动从类型注解生成参数 schema）
  - docstring 不是写给同事的，是写给模型看的"使用说明书"，
    模型据此判断"什么时候该用这个工具"，所以必须写清楚使用场景。
"""

import ast
import math
import operator
import time
from datetime import datetime

from langchain_core.tools import tool

from app.agent.trace import record, retrieval_sources_var
from app.core.context import current_tenant_id
from app.rag.retriever import debug_search
from app.rag.service import build_sources


@tool
def search_knowledge_base(query: str) -> str:
    """检索企业内部知识库，返回与问题相关的制度/文档原文片段。

    当用户询问公司内部信息时使用，例如：考勤请假、年假天数、报销流程、
    远程办公规定、员工制度等。凡是"公司/我们/内部规定"类问题都应优先调用。

    Args:
        query: 具体的问题或检索关键词，例如"入职满三年有几天年假"
    """
    started = time.perf_counter()
    tenant_id = current_tenant_id()
    debug = debug_search(query, tenant_id=tenant_id)
    parents = debug.get("parents") or []
    sources = build_sources(parents, tenant_id=tenant_id)
    # 不能在这里 set 新值：LangGraph 节点在子任务上下文中执行，set 不会回传父任务。
    # 父任务预先放了一个 list，这里原地合并它，结果才能被 run_agent 读取。
    holder = retrieval_sources_var.get()
    if isinstance(holder, list):
        existing_by_chunk = {int(s["chunk_id"]): s for s in holder}
        for source in sources:
            chunk_id = int(source["chunk_id"])
            if chunk_id in existing_by_chunk:
                source["index"] = existing_by_chunk[chunk_id]["index"]
            else:
                source["index"] = len(holder) + 1
                holder.append(source)
                existing_by_chunk[chunk_id] = source
    record({
        "type": "retrieval", "name": "hybrid_search", "status": "ok",
        "duration_ms": int((time.perf_counter() - started) * 1000),
        "args": {"query": query},
        "summary": f"向量/BM25 → RRF → 精排 → {len(sources)} 个 parent 证据",
        "debug": {
            "vector": debug.get("vector", [])[:5],
            "keyword": debug.get("keyword", [])[:5],
            "rrf": debug.get("rrf", [])[:5],
            "reranked": debug.get("reranked", [])[:5],
            "parents": parents,
        },
    })
    if not sources:
        return "知识库中未检索到相关内容。"

    # 使用全局稳定的资料编号，多次检索时引用仍可对应到同一来源
    blocks = [
        f"【资料{source['index']}】(文档id={source['document_id']})\n{source['content']}"
        for source in sources
    ]
    return "\n\n".join(blocks) + "\n\n引用要求：回答中每个事实后用 [编号] 标注来源，例如 [1]。"


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression: str) -> float | int:
    """只允许数字、小数点、括号和算术运算符，杜绝名称/属性/函数调用。"""
    expression = (expression or "").strip()
    if not expression or len(expression) > 200:
        raise ValueError("表达式为空或超过 200 字符")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("幂指数过大")
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("只支持数字和 + - * / // % ** 运算")

    result = evaluate(tree)
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("计算结果不是有限数")
    return result


@tool
def calculator(expression: str) -> str:
    """数学计算器，执行加减乘除、括号等基本运算。

    当需要精确数值计算时使用，例如"报销 3 次每次 250 一共多少"。
    不要自己心算，把算式交给本工具以保证准确。

    Args:
        expression: 合法的数学表达式字符串，例如 "2 + 3 * 4"
    """
    try:
        result = safe_calculate(expression)
        return f"{expression} = {result}"
    except Exception as e:
        # 工具出错不能让整个 Agent 崩：把错误信息作为字符串返回给模型，
        # 模型看到后可以修正参数重试，这是 Agent 鲁棒性的重要细节。
        return f"计算失败：{e}"


@tool
def get_current_time() -> str:
    """获取当前的日期和时间。

    当用户问"现在几点""今天几号""周几"等与当前时刻有关的问题时使用。
    无参数。
    """
    now = datetime.now()
    return f"当前时间：{now.strftime('%Y-%m-%d %H:%M:%S')}"


# 所有可暴露给模型的工具汇总。
# Agent 构图时把这个列表 bind_tools 给 LLM，模型从中自主选择。
ALL_TOOLS = [
    search_knowledge_base,
    calculator,
    get_current_time,
]

# 工具名 -> 工具对象 的索引。
# 模型返回 tool_calls 时只给工具"名字"，执行节点靠这张表找到真正的函数。
TOOL_MAP = {t.name: t for t in ALL_TOOLS}


def extend_tools(extra_tools: list) -> tuple[list, dict]:
    """把 MCP 等外部工具并入 Agent 工具集（按名字去重，内置工具优先）。

    返回 (工具列表, 工具名映射)，供构图时注入，避免污染模块级 ALL_TOOLS。
    """
    merged = list(ALL_TOOLS)
    merged_map = dict(TOOL_MAP)
    for tool in extra_tools or []:
        name = getattr(tool, "name", None)
        if name and name not in merged_map:
            merged.append(tool)
            merged_map[name] = tool
    return merged, merged_map
