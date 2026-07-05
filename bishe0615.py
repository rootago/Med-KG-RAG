# -*- coding: utf-8 -*-
"""0604 版 LangGraph 多智能体出院小结流程。

这个文件是独立的 0604 版实现，已经把 0324 版里调好的 Agent、prompt、
RAG 类和 patch 规则合并进来，只把流程编排迁移成两个图：

1. patient_graph：单个病人的 Agent/RAG/投票/Judge 修订闭环
2. batch_graph：批量 JSON 加载、断点续跑、并发处理和进度保存

正式运行建议安装真实 LangGraph：

    pip install langgraph

如果没有安装 LangGraph，本文件会使用一个很小的本地兼容 runner，
这样仍然可以先检查命令行参数、状态传递和图连接是否正常。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, TypedDict


# -----------------------------------------------------------------------------
# LangGraph import and local fallback
# -----------------------------------------------------------------------------
# 正式环境装了 langgraph 时，下面会直接使用官方 StateGraph。没有安装时，
# 这里提供一个极小的兼容 runner，方便先检查脚本、CLI 和图连接是否正确。
try:
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
    LANGGRAPH_IMPORT_ERROR: Optional[BaseException] = None
except ImportError as exc:
    # 这个 fallback 只实现本文件用到的 add_node/add_edge/conditional_edges/invoke，
    # 不等价于完整 LangGraph，也不提供 checkpoint、streaming、可视化等能力。
    LANGGRAPH_AVAILABLE = False
    LANGGRAPH_IMPORT_ERROR = exc
    END = "__end__"

    class _CompiledMiniGraph:
        """把节点和边保存下来，并按顺序执行的本地简化图运行器。"""

        def __init__(
            self,
            nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]],
            edges: Dict[str, str],
            conditional_edges: Dict[str, Tuple[Callable[[Dict[str, Any]], str], Dict[str, str]]],
            entry_point: str,
        ) -> None:
            self.nodes = nodes
            self.edges = edges
            self.conditional_edges = conditional_edges
            self.entry_point = entry_point

        def invoke(self, initial_state: Dict[str, Any]) -> Dict[str, Any]:
            """从入口节点开始执行，直到走到 END。"""

            state = dict(initial_state)
            node_name = self.entry_point
            while node_name != END:
                updates = self.nodes[node_name](state)
                if updates:
                    state.update(updates)
                if node_name in self.conditional_edges:
                    route_func, route_map = self.conditional_edges[node_name]
                    node_name = route_map[route_func(state)]
                else:
                    node_name = self.edges.get(node_name, END)
            return state

    class StateGraph:  # type: ignore[no-redef]
        """没有安装 LangGraph 时使用的最小 StateGraph 替身。"""

        def __init__(self, _state_type: Any) -> None:
            # state_type 在官方 LangGraph 里用于类型标注；fallback 里只保留接口。
            self.nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
            self.edges: Dict[str, str] = {}
            self.conditional_edges: Dict[str, Tuple[Callable[[Dict[str, Any]], str], Dict[str, str]]] = {}
            self.entry_point = ""

        def add_node(self, name: str, func: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
            self.nodes[name] = func

        def set_entry_point(self, name: str) -> None:
            self.entry_point = name

        def add_edge(self, start: str, end: str) -> None:
            self.edges[start] = end

        def add_conditional_edges(
            self,
            start: str,
            route_func: Callable[[Dict[str, Any]], str],
            route_map: Dict[str, str],
        ) -> None:
            self.conditional_edges[start] = (route_func, route_map)

        def compile(self) -> _CompiledMiniGraph:
            return _CompiledMiniGraph(self.nodes, self.edges, self.conditional_edges, self.entry_point)



# -----------------------------------------------------------------------------
# Self-contained legacy Agent/RAG implementation copied from bishe0324
# -----------------------------------------------------------------------------
# 从这里开始到 patch 工具函数，都是 0324 版已经调好的核心能力：
# 数据库配置、API key 管理、LLM 调用、向量检索、Scope-RAG、Agent1-5、
# 投票解析和 Judge patch 应用。0604 不再 import bishe0324，后续直接改本文件。
import random
import threading
from collections import defaultdict

import numpy as np
try:
    from openai import OpenAI
    import openai
except ImportError:
    OpenAI = None

    class _MissingOpenAI:
        """缺少 openai 包时的占位对象，让 --help/空跑仍能执行。"""

        RateLimitError = Exception
        APIError = Exception
        APITimeoutError = Exception

    openai = _MissingOpenAI()

try:
    import pymysql
except ImportError:
    pymysql = None

# ==============================================================================
# 新增：有效时间片段追踪器 (基于区间合并算法)
# ==============================================================================
class ProcessTimeTracker:
    def __init__(self):
        self.lock = threading.Lock()
        # 记录每个病人的有效工作时间段 (start, end)
        self.intervals = defaultdict(list)

    def add_interval(self, patient_id, start_t, end_t):
        if not patient_id: return
        with self.lock:
            self.intervals[patient_id].append((start_t, end_t))

    def get_effective_time(self, patient_id):
        with self.lock:
            if patient_id not in self.intervals:
                return 0.0
            ivs = self.intervals[patient_id]
            if not ivs:
                return 0.0

            # 区间合并算法：求所有并行/串行任务的有效时间并集
            ivs.sort(key=lambda x: x[0])
            merged = [ivs[0]]
            for current in ivs[1:]:
                prev = merged[-1]
                if current[0] <= prev[1]:
                    # 有重叠，合并区间
                    merged[-1] = (prev[0], max(prev[1], current[1]))
                else:
                    # 无重叠，追加独立区间
                    merged.append(current)

            # 累加合并后的有效区间时长
            total = sum(end - start for start, end in merged)
            return total

    def clear(self, patient_id):
        with self.lock:
            if patient_id in self.intervals:
                del self.intervals[patient_id]

# 全局实例化统计器
TIME_TRACKER = ProcessTimeTracker()

# ==============================================================================
# 0. MySQL 数据库配置 (保持与建库脚本一致)
# ==============================================================================
def _read_env_list(name: str) -> List[str]:
    """Read comma/newline separated secrets from an environment variable."""

    raw = os.getenv(name, "")
    if not raw.strip():
        return []
    parts = re.split(r"[\n,;]+", raw)
    return [item.strip() for item in parts if item.strip()]


DB_CONFIG = {
    'host': os.getenv('BISHE_DB_HOST', '127.0.0.1'),
    'port': int(os.getenv('BISHE_DB_PORT', '3306')),
    'user': os.getenv('BISHE_DB_USER', 'root'),
    'password': os.getenv('BISHE_DB_PASSWORD', ''),
    'database': os.getenv('BISHE_DB_NAME', 'bishe'),
    'charset': os.getenv('BISHE_DB_CHARSET', 'utf8mb4')
}
# ==============================================================================
# 0. LLM 接口 (Mock & Real)
# ==============================================================================

API_KEYS = _read_env_list("BISHE_API_KEYS") or _read_env_list("SILICONFLOW_API_KEYS")
LLM_BASE_URL = "https://api.siliconflow.cn/v1"
LLM_TIMEOUT = 180.0
DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-14B-Instruct"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"

class SmartKeyManager:
    """全局智能 Key 调度器（加入占用锁 + 合理排队）"""
    def __init__(self, api_keys, base_url="https://api.siliconflow.cn/v1", llm_timeout=180.0):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.key_cooldowns = {k: 0.0 for k in api_keys}
        self.base_url = base_url
        self.llm_timeout = llm_timeout
        self.clients = {}
        if OpenAI is not None:
            self.clients = {k: OpenAI(api_key=k, base_url=base_url, timeout=llm_timeout) for k in api_keys}

        self.waiting_tickets = []
        self.in_use = set()  # ✅ 新增：记录正在被占用的 key

    def get_available_client(self, req_start_time):
        """获取客户端。req_start_time 越老，优先级越高"""
        if OpenAI is None:
            raise RuntimeError("缺少 openai 包，请先运行 pip install -r requirements_0521.txt")
        if not self.key_cooldowns:
            raise RuntimeError("未配置 LLM API key，请设置 BISHE_API_KEYS 或 SILICONFLOW_API_KEYS")

        my_ticket = (req_start_time, threading.get_ident())

        with self.cond:
            if my_ticket not in self.waiting_tickets:
                self.waiting_tickets.append(my_ticket)

            while True:
                now = time.time()
                # ✅ 只挑选：已解封 + 未被占用 的 key
                available_keys = [
                    k for k, unban_time in self.key_cooldowns.items()
                    if now >= unban_time and k not in self.in_use
                ]

                if available_keys:
                    self.waiting_tickets.sort(key=lambda x: x[0])
                    my_rank = self.waiting_tickets.index(my_ticket)

                    if my_rank < max(1, len(available_keys) * 2):
                        chosen_key = random.choice(available_keys)
                        self.waiting_tickets.remove(my_ticket)
                        self.in_use.add(chosen_key)  # ✅ 标记占用
                        return self.clients[chosen_key], chosen_key

                # ✅ 没 key 就等待，被释放时会唤醒
                self.cond.wait(timeout=0.5)

    def report_rate_limit(self, key, cooldown_seconds=20):
        with self.cond:
            self.key_cooldowns[key] = time.time() + cooldown_seconds
            self.cond.notify_all()

    def release_key(self, key):
        """✅ 释放 key，其他线程才可继续使用"""
        with self.cond:
            if key in self.in_use:
                self.in_use.remove(key)
            self.cond.notify_all()


# 全局实例化调度器
KEY_MANAGER = SmartKeyManager(API_KEYS, base_url=LLM_BASE_URL, llm_timeout=LLM_TIMEOUT)

class BaseLLM:
    def generate(self, prompt: str) -> str: raise NotImplementedError

class RealSmallLLM(BaseLLM):
    def __init__(self, patient_id=None, model_name=DEFAULT_LLM_MODEL): # THUDM/GLM-Z1-9B-0414  Qwen/Qwen2.5-14B-Instruct
        self.model_name = model_name
        self.patient_id = patient_id

    def generate(self, prompt: str, system_role="你是一个专业的医疗文书处理助手。") -> str:
        max_retries = 50
        # 反正现在如果所有 Key 都在冷却，它会在调度器里以 0.5 秒为步长安静等待，不会乱耗 CPU。
        # 【新增】：在循环外获取最初始的“排队时间”，即使重试，你的资历也会越来越老！
        ticket_time = time.time()

        for attempt in range(max_retries):
            # 1. 拿着排队号去要 Key
            client, used_key = KEY_MANAGER.get_available_client(ticket_time)

            req_start = time.time()
            try:
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_role},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.1,
                    stream=False
                )
                req_end = time.time()

                if self.patient_id:
                    TIME_TRACKER.add_interval(self.patient_id, req_start, req_end)

                return response.choices[0].message.content

            except (openai.RateLimitError, openai.APIError, openai.APITimeoutError) as e:
                err_msg = str(e)
                if "429" in err_msg or "RateLimit" in err_msg or "Too Many Requests" in err_msg or isinstance(e, openai.APITimeoutError):
                    print(f"    [限流] 当前 Key 冷却20秒，排队序列自动升维插队... ({attempt+1}/{max_retries})")
                    KEY_MANAGER.report_rate_limit(used_key, cooldown_seconds=20)

                    # 【核心修改】：删掉了之前这里的 time.sleep(random.uniform(1.5, 4.0))！
                    # 直接 continue 进入下一次循环，由于你的 ticket_time 是旧的，管理器会直接把你保送到队伍最前面！
                    time.sleep(1)
                    continue
                else:
                    return f"【模型调用失败】APIError: {err_msg}"
            except Exception as e:
                return f"【模型调用失败】: {str(e)}"
            finally:
                # ✅ 无论成功/失败/限流，都释放 key
                KEY_MANAGER.release_key(used_key)

        return "【失败】已达到最大重试次数，可能并发量过高或所有Key均被严重限流。"

class VectorDatabase:
    def __init__(self, db_conn, patient_id):
        self.patient_id = patient_id

        self.vectors = []
        self.rows = []          # 新：保存每个 chunk 的完整元数据
        self.norms = np.array([])

        load_start = time.time()
        # 优先从新表加载；若失败再回退旧表
        self._load_from_mysql(db_conn)
        if self.patient_id:
            TIME_TRACKER.add_interval(self.patient_id, load_start, time.time())

    def _load_from_mysql(self, db_conn):
        """
        新版：
        1. 优先读取 patient_evidence_chunks + patient_source_records
        2. 如果新表不存在/没数据，则兼容回退到旧的 patient_vectors
        """
        cursor = db_conn.cursor(pymysql.cursors.DictCursor)

        try:
            sql = """
                SELECT
                    c.id AS chunk_id,
                    c.patient_id,
                    c.source_record_id,
                    c.source_name,
                    c.source_type,
                    c.record_time,
                    c.anchor_date,
                    c.chunk_type,
                    c.chunk_index,
                    c.chunk_text,
                    c.vector,
                    r.title,
                    r.full_text
                FROM patient_evidence_chunks c
                LEFT JOIN patient_source_records r
                    ON c.source_record_id = r.id
                WHERE c.patient_id = %s
                ORDER BY c.source_record_id ASC, c.chunk_index ASC
            """
            cursor.execute(sql, (self.patient_id,))
            rows = cursor.fetchall()

            if rows:
                for row in rows:
                    vec_raw = row.get("vector")
                    try:
                        vec = json.loads(vec_raw) if isinstance(vec_raw, str) else vec_raw
                    except Exception:
                        continue

                    if not isinstance(vec, list):
                        continue

                    chunk_row = {
                        "chunk_id": row.get("chunk_id"),
                        "patient_id": row.get("patient_id"),
                        "source_record_id": row.get("source_record_id"),
                        "source_name": row.get("source_name", ""),
                        "source_type": row.get("source_type", ""),
                        "record_time": row.get("record_time", ""),
                        "anchor_date": row.get("anchor_date", ""),
                        "chunk_type": row.get("chunk_type", ""),
                        "chunk_index": row.get("chunk_index", 0),
                        "chunk_text": row.get("chunk_text", "") or "",
                        "title": row.get("title", "") or "",
                        "full_text": row.get("full_text", "") or "",
                        # 保留旧字段名，兼容你原本的其他逻辑
                        "content": row.get("chunk_text", "") or ""
                    }

                    self.rows.append(chunk_row)
                    self.vectors.append(vec)

                if self.vectors:
                    self.vectors = np.array(self.vectors, dtype=float)
                    self.norms = np.linalg.norm(self.vectors, axis=1)
                    cursor.close()
                    return

        except Exception as e:
            print(f"[VectorDatabase] 新表加载失败，回退旧表 patient_vectors：{e}")

        # -------- 回退到旧表 --------
        try:
            cursor.execute(
                "SELECT content, vector FROM patient_vectors WHERE patient_id = %s",
                (self.patient_id,)
            )
            old_rows = cursor.fetchall()

            for idx, row in enumerate(old_rows):
                try:
                    vec = json.loads(row["vector"]) if isinstance(row["vector"], str) else row["vector"]
                except Exception:
                    continue

                if not isinstance(vec, list):
                    continue

                content = row.get("content", "") or ""
                self.rows.append({
                    "chunk_id": None,
                    "patient_id": self.patient_id,
                    "source_record_id": None,
                    "source_name": "",
                    "source_type": "",
                    "record_time": "",
                    "anchor_date": "",
                    "chunk_type": "",
                    "chunk_index": idx,
                    "chunk_text": content,
                    "title": "",
                    "full_text": "",
                    "content": content
                })
                self.vectors.append(vec)

        finally:
            cursor.close()

        if self.vectors:
            self.vectors = np.array(self.vectors, dtype=float)
            self.norms = np.linalg.norm(self.vectors, axis=1)
        else:
            self.vectors = np.empty((0, 2560))
            self.norms = np.array([])

    def get_embedding(self, text: str):
        text = text.replace("\n", " ")
        if not text:
            return np.zeros(2560).tolist()

        max_retries = 50
        ticket_time = time.time()

        for attempt in range(max_retries):
            client, used_key = KEY_MANAGER.get_available_client(ticket_time)
            req_start = time.time()
            try:
                resp = client.embeddings.create(
                    input=[text],
                    model=EMBEDDING_MODEL
                )
                req_end = time.time()
                if self.patient_id:
                    TIME_TRACKER.add_interval(self.patient_id, req_start, req_end)
                return resp.data[0].embedding

            except (openai.RateLimitError, openai.APIError, openai.APITimeoutError) as e:
                err_msg = str(e)
                if "429" in err_msg or "RateLimit" in err_msg or isinstance(e, openai.APITimeoutError):
                    KEY_MANAGER.report_rate_limit(used_key, cooldown_seconds=10)
                    time.sleep(1)
                    continue
                return np.zeros(2560).tolist()

            except Exception:
                return np.zeros(2560).tolist()

            finally:
                KEY_MANAGER.release_key(used_key)

        return np.zeros(2560).tolist()

    def search(self, query: str, top_k=4):
        """
        新版 search：
        - 检索 chunk
        - 返回 chunk + 父记录 full_text
        - 保留 content 字段兼容旧逻辑
        """
        search_start = time.time()
        if len(self.vectors) == 0:
            return []

        query_vec = np.array(self.get_embedding(query), dtype=float)
        norm_q = np.linalg.norm(query_vec)
        if norm_q == 0:
            return []

        similarities = np.dot(self.vectors, query_vec) / (norm_q * self.norms + 1e-9)
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            row = dict(self.rows[idx])
            row["score"] = float(similarities[idx])
            # content 保持兼容
            row["content"] = row.get("chunk_text", "")
            results.append(row)

        if self.patient_id:
            TIME_TRACKER.add_interval(self.patient_id, search_start, time.time())

        return results


# ==============================================================================
# 1. Scope-RAG Controller (按病历结构划分档案域、病程域、检查检验域)
# ==============================================================================
class ScopeRAGEngine:
    def __init__(self, patient_data_list):
        # 1. 数据清洗与分流
        self.raw_data = patient_data_list

        exclude_keywords = [
            "出院小结"
        ]

        self.sorted_data = sorted(
            [x for x in patient_data_list if not any(k in x.get("来源", "") for k in exclude_keywords)],
            key=lambda x: x.get("记录时间") or x.get("匹配依据时间") or "0000"
        )


        # 基础文本池：医生手写记录，供档案域和病程域抽取使用。
        self.note_db = [x for x in self.sorted_data if any(k in x.get("来源", "") for k in ["入院", "病程", "查房"])]

        # 结构化检验池：机器生成数据，供检查检验域中的 Agent4 查漏补缺。
        self.lab_db = {}
        for item in self.sorted_data:
            if "检验报告" in item.get("来源", ""):
                date = (item.get("时间") or "unknown")[:10]
                if date not in self.lab_db: self.lab_db[date] = []
                # 将结构化数据扁平化为字符串，方便 LLM 阅读
                metrics = item.get("指标数据", {})
                if isinstance(metrics, dict):
                    # 筛选逻辑：为了节省Token，优先保留带箭头或关键指标（这里暂全量，依靠LLM筛选）
                    summary = ", ".join([f"{k}:{v}" for k, v in metrics.items()])
                    self.lab_db[date].append(f"{item.get('检验项目','')}: {summary}")

    def retrieve_archive_scope(self):
        """
        [档案域]
        Header逻辑修正：首次病程 -> 入院记录 -> 兜底
        Footer逻辑修正：提取查房记录的完整上下文，供 Agent 分析职级和姓名
        """
        # --- Header 查找逻辑 ---
        header_content = ""
        # 优先级 1: 首次病程录
        for item in self.note_db:
            if "首次病程录" in item.get("来源", ""):
                header_content = item.get("内容", "")
                break

        # 优先级 2: 入院记录 (如果没找到首次病程)
        if not header_content:
            for item in self.note_db:
                if "入院记录" in item.get("来源", ""):
                    header_content = item.get("内容", "")
                    break

        # 优先级 3: 兜底 (第一条记录)
        if not header_content and self.note_db:
            header_content = self.note_db[0]["内容"]

        # --- Footer 查找逻辑 ---
        # 提取所有查房记录的“首行”和“尾行”，因为职级通常在标题，签名在结尾
        footer_contexts = []
        for item in self.note_db:
            if "查房记录" in item.get("来源", ""):
                content = item.get("内容", "")
                lines = content.split('\n')
                # 取前3行(含标题/职级) 和 后3行(含签名)
                context_snippet = "\n".join(lines[:3] + ["..."] + lines[-3:])
                footer_contexts.append(f"【{item.get('记录时间','')}】\n{context_snippet}")

        return header_content, "\n".join(footer_contexts)

    def retrieve_course_scope(self):
        """[病程域] 提取首次病程、查房记录和末次记录，供 Agent2 生成诊疗经过。"""
        # 1. 提取病程记录文本
        first_course_docs = []
        ward_round_docs =[]
        for item in self.note_db:
            source = item.get("来源", "")
            if "首次病程录" in source:
                first_course_docs.append(f"【{source}】:\n{item.get('内容','')}")
            elif "查房记录" in source:
                ward_round_docs.append(f"【{source}】:\n{item.get('内容','')}")

        last_doc = self.note_db[-1]["内容"] if self.note_db else ""



        return "\n".join(first_course_docs), ward_round_docs, last_doc

    def retrieve_logic_scope(self):
        """兼容旧名称：病程域。请优先使用 retrieve_course_scope。"""
        return self.retrieve_course_scope()

    def retrieve_exam_lab_scope(self):
        """
        [检查检验域]
        同时返回【查房文本流】和【结构化检查/检验数据流】。
        返回：查房记录文本流（供 Agent3/4 从医生描述中找检查、检验线索）、
        结构化检验字典（提供精确数值和完整项目）、结构化检查报告文本。
        """
        # 1. 文本流 (只取查房记录，排除入院时的旧数据)
        valid_notes = [
            x for x in self.note_db
            if "查房" in x.get("来源", "") and "入院" not in x.get("来源", "") and "首次" not in x.get("来源", "")
        ]
        text_stream = "\n".join([f"【{x.get('记录时间','')} 查房记录】{x.get('内容','')}" for x in valid_notes])

        # 2. 提取结构化检查报告 (影像、超声、心电图等)
        exam_docs = []
        # 从全量数据中筛选“检查报告”
        for item in self.sorted_data:
            if "检查报告" in item.get("来源", ""):
                date = item.get("时间", "未知日期")
                project = item.get("检查项目", "")
                conclusion = item.get("检查结论", "")
                exam_docs.append(f"日期：{date} | 检查项目：{project} | 结论：{conclusion}")
        exam_stream = "\n".join(exam_docs)

        return text_stream, self.lab_db, exam_stream

    def retrieve_evidence_scope(self):
        """兼容旧名称：检查检验域。请优先使用 retrieve_exam_lab_scope。"""
        return self.retrieve_exam_lab_scope()



# ==============================================================================
# 2. Agents 定义
# ==============================================================================

class Agent1_Admin:
    def run(self, llm, header_src, footer_src, last_note, external_id):


        prompt = f"""
        任务：提取档案信息。

        【资料A：入院/首程头】
        {header_src}

        【资料B：查房记录上下文 (含职级和签名)】
        {footer_src}

        【资料C：末次记录】
        {last_note}

        【已知系统住院号(ID)】：{external_id}

        请严格按以下逻辑提取并输出 JSON：

        1. **基本信息**：性别、年龄、住院号、入院时间、出院时间（资料C时间）。
           - 时间格式为YYYY-MM-DD

        2. **分离入院情况与查体** (关键！)：从【资料A】中提取
           - "入院情况"：格式为：“因/以 ... 入院”。请不要提取多余内容，入院情况只有这么一句话“因/以 ... 入院”。
           - "查体"：**独立提取**【资料A】中的查体内容（包含T、P、R、TP、神清、呼吸音等阴性/阳性体征等），不要提取其他位置的查体内容。
           - 严禁将查体合并到入院情况中。

        3. **医生签名列表**：
           - 分析资料B。通常格式为："2020-xx-xx [xxx主任医师] 查房记录 ... 医师签名：[xxx]"。
           - 提取所有出现过的名字，并按职级归类。
           - 允许每个职级有多个名字，允许有实习医师。
           - 输出列表格式，如 ["xxx"]。

        4. **出院信息**：
           - 入院诊断：提取【资料A】中的初步诊断部分
           - 出院诊断：提取【资料C】中的诊断部分
           - 出院情况：提取【资料C】的目前情况部分（一般出现在【资料C】诊断部分后面）,即找到从**目前情况**开始到**出院医嘱**之前的部分，去掉可能出现的“特殊检查：指标 数值”这类内容，另外的全部提取出来。
           - 出院医嘱：提取【资料C】中的出院医嘱


        输出 JSON 结构：
        {{
            "性别": "", "年龄": "", "住院号": "", "入院时间": "", "出院时间": "",
            "主任医师列表": [], "主治医师列表": [], "住院医师列表": [], "实习医师列表": [],
            "入院情况": "", "查体": "", "入院诊断": "",
            "出院诊断": "", "出院情况": "", "出院医嘱": ""
        }}
        """
        return llm.generate(prompt, system_role="你是一个细心的医疗档案管理员。")

    def vote(self, llm, summary: dict, evidence: str, round_idx: int = 0, max_loops: int = 5) -> Tuple[str, str]:
        """
        Agent1：只抓基础信息里的高价值错误
        并且轮次越往后越保守
        """
        target_content = (
            f"入院时间：{summary.get('入院时间')}\n"
            f"出院/死亡时间：{summary.get('出院时间')}\n"
            f"入院情况：{summary.get('入院情况（包括主要症状和体征）')}\n\n\n\n\n"
            f"查体：{summary.get('查体', '')}\n"
            f"诊断：{summary.get('出院诊断')}"
        )

        if round_idx <= 0:
            round_rule = """
    【当前轮次：第1轮（初步纠错轮）】
    - 你可以抓“明显且高价值”的基础信息错误。
    - 但仍然禁止吹毛求疵。
    - 若只是措辞一般、信息略简、格式不够漂亮，一律 approve。
    """
        elif round_idx == 1:
            round_rule = """
    【当前轮次：第2轮（严格复核轮）】
    - 现在你必须比第1轮更保守。
    - 只有在“证据明确”或“字段结构错误非常明显”时，才允许 reject。
    - 如果只是可能有点问题、但不够铁证，请 approve。
    - 尤其不要因为轻微查体混入、轻微诊断措辞差异而 reject。
    """
        else:
            round_rule = """
    【当前轮次：第3轮及以后（收敛确认轮）】
    - 默认 approve。
    - 只有以下极少数情况才允许 reject：
    1. 出院时间明显早于入院时间；
    2. 入院情况中明显混入整段查体内容；
    3. 出院诊断与证据直接矛盾，且矛盾非常明确；
    4. 查体字段出现明显结构性错放。
    - 若不是上述级别的问题，一律 approve。
    - 宁可漏掉一般问题，也不要误报。
    """

        prompt = f"""
    你现在是【病案室管理员】。请核查病历【待核查文书】的基础信息。

    你的目标不是吹毛求疵，而是筛出**最值得进入讨论的一处高价值错误**。

    【高价值错误定义】：
    只有同时满足以下三个条件时，才允许 reject：
    1. 错误明确：证据明确支持，或文书本身明显违反字段规则；
    2. 影响较大：会明显影响字段质量、结构正确性或最终评分；
    3. 可短修复：可以通过 delete / replace / append 之一做短 patch 修复。

    以下情况必须 approve，不要反对：
    - 纯风格差异、标点、措辞不够优雅
    - 证据里没检索到，但文书本身未自相矛盾
    - 轻微冗余但不影响结构
    - 模糊怀疑、证据不足的猜测
    - 轻微诊断命名差异、排序差异、括号差异
    - 只是还能写得更好

    {round_rule}

    【待核查文书】：
    <DRAFT_TO_VERIFY>
    {target_content}
    </DRAFT_TO_VERIFY>

    【参考证据】：
    <DATABASE_EVIDENCE>
    {evidence}
    </DATABASE_EVIDENCE>

    【请按以下优先级核查，只抓最重要的一处问题】：

    1. 时间逻辑（最高优先级，高价值）：
    - 出院时间早于入院时间 -> reject

    2. 字段结构错误（高价值）：
    - “入院情况”应该基本是“因/以……入院”这类入院主诉式总结
    - “查体”必须独立存放
    - 严禁将 T/P/R/BP、肺部听诊、腹部查体、肌力等查体内容混进“入院情况”
    - 但不要因为入院情况里有少量症状补充就吹毛求疵，只有明显混入整段查体时才 reject

    3. 查体来源错误（中高价值）：
    - “查体”应优先对应入院时查体
    - 如果证据里只有查房记录查体，而没有明确入院查体证据，不要轻易反对
    - 只有当文书中的查体与明确入院查体证据明显冲突时才 reject

    4. 诊断错误（高价值）：
    - 当证据明确显示出院诊断与文书中的出院诊断明显冲突时 -> reject
    - 如果只是诊断顺序、括号、轻微表述不同 -> approve

    请注意：
    - 只能指出一个最重要、最确定的问题
    - 如果没有高价值错误，必须 approve
    - 优先抓：时间矛盾、字段混栏、明显诊断冲突
    - 不要抓风格问题
    - 第2轮比第1轮更保守，第3轮及以后原则上默认 approve

    你输出 JSON 时，field 必须使用以下固定字段代码：
    ADM_COND = 入院情况（包括主要症状和体征）
    PHYSICAL = 查体
    DIAG_OUT = 出院诊断
    COND_OUT = 出院情况（包括主要症状和体征）
    ADM_DATE = 入院时间
    DIS_DATE = 出院时间
    DIAG_IN = 入院诊断

    field 只能从以下值中选择一个：
    ADM_COND / PHYSICAL / DIAG_OUT / COND_OUT / ADM_DATE / DIS_DATE / DIAG_IN

    请严格输出一个 JSON，不要输出任何解释、markdown、额外文本。

    如果认为内容没有明确高价值错误，输出：
    {{
    "decision": "approve",
    "field": "",
    "error_type": "",
    "bad_span": "",
    "evidence_quote": "",
    "fix_action": "keep",
    "suggested_rewrite": "",
    "append_text": "",
    "reason": ""
    }}

    如果认为内容存在明确高价值错误，输出：
    {{
    "decision": "reject",
    "field": "字段短名",
    "error_type": "错误类型",
    "bad_span": "待核查文书中的错误片段",
    "evidence_quote": "证据中的关键原文；若为纯结构错误可简要说明",
    "fix_action": "delete 或 replace 或 append",
    "suggested_rewrite": "若 fix_action=replace，则填写替换后的局部文本；否则留空",
    "append_text": "若 fix_action=append，则填写需新增的短内容；否则留空",
    "reason": "一句话说明为什么这是高价值错误"
    }}

    额外限制：
    - suggested_rewrite 必须尽量短
    - append_text 必须尽量短
    - 不要整段重写
    """

        return llm.generate(prompt, system_role="你是一名病案室质控管理员。"), "Agent1"



class Agent2_CourseWriter:
    """专职负责撰写诊疗经过"""
    def run(self, llm, first_course_src, ward_round_src, last_note):
        prompt = f"""
        你是一名临床医生。请根据提供的病历数据，撰写出院小结中的【诊疗经过】。

        ### 待处理数据
        【首次病程录】：
        {first_course_src}

        【查房记录】：
        {ward_round_src}

        【最后查房记录】：
        {last_note}

        **【核心提取与整理步骤】（请严格按顺序执行）**：

        **Step 1. 提取首程**：
        查看【首次病程录】中的“四、诊疗计划”，提取核心的药物和治疗手段。
        - 格式：强制以“患者入院后完善相关检查，”作为起手式。
        - 浓缩规则：将具体的常规药名归纳并合并（如：予头孢呋辛+左氧氟沙星抗感染，氨溴索化痰，雾化扩支，降压、降脂等对症支持治疗）。

        **Step 2. 梳理病情演变与关键节点（核心）**：
        通读【查房记录】，**强制寻找**每一条记录后半部分的以下关键锚点词或类似意思的词：**“诊疗计划”、“诊疗意见”、“治疗上”、“今日处理”、“处理”**。将这些词之后、直到结尾（去除医生签名）的内容全部提取出来作为“原始素材”。
        **不要罗列每天的计划**，而是寻找并提炼以下“高价值信息”串联到开篇之后：
        1. **症状的改善**（如：治疗后患者咳嗽咳痰症状减轻、体温平稳）。
        2. **关键复查结果**（寻找记录中的影像学或重要化验复查，如：10-13复查胸部CT平扫提示肺部感染灶明显吸收。允许使用“月-日”格式保留关键复查时间）。
        3. **特殊重大干预**（如有则绝对保留：如“予以红细胞悬液输血纠正贫血”、“突发病情变化行抢救”、“行XXX手术”等）。

        **Step 3. 严格执行“负面清洗”（关键去重过滤）**：
        在撰写过程中，**绝对禁止**出现以下流水账式的表述：
        - 绝对禁止包含：“继续观察病情变化”、“继观”、“继续予以/继续给予”、“维持原治疗”、“余暂无特殊调整”、“注意维持水电解质平衡”等维持性废话。
        - 绝对禁止包含：“拟明日出院”、“今日可再次给予”、“明日复查”等带有主观意图的时间词。
        - 绝对禁止按天数罗列（如“入院第一天...第二天...”）。

        **Step 4. 结尾提取**：
        在【最后查房记录】中，不需要提取大段总结，只需要寻找类似于“上级医师查房后同意出院”、“现病情好转，予以出院”或者“家属签字要求出院，按自动出院办理”等简短语句，直接作为诊疗经过的结尾。不要提取具体的出院带药医嘱。

        **Step 5. 格式化输出**：
        - 将上述Step 1到Step 4提取的内容，平滑、通顺地融合成一段完整的文字，**不需要对医学含义进行润色或随意篡改**。
        - 绝对不要输出“1. 2. 3.”这样的分点列表。
        - 只输出一段连贯的纯文本字符串，不要使用任何Markdown标记或多余的解释，字数约 100-300 字。

        """
        return llm.generate(prompt, system_role="你是一个专注于总结病程的临床医生。")

    def vote(self, llm, summary: dict, evidence: str, round_idx: int = 0, max_loops: int = 5) -> Tuple[str, str]:
        target_content = f"诊疗经过：{summary.get('诊疗经过（包括手术情况及日期）')}"

        if round_idx <= 0:
            round_rule = """
    【当前轮次：第1轮（初步纠错轮）】
    - 可以抓明显的高价值问题：重复崩溃、明显流水账、日记式排版、重大事实冲突。
    - 但仍然不要因为句子不够漂亮、还可以再压缩而 reject。
    """
        elif round_idx == 1:
            round_rule = """
    【当前轮次：第2轮（严格复核轮）】
    - 必须比第1轮更保守。
    - 只有在问题非常明显、而且明显拉低“诊疗经过”质量时，才允许 reject。
    - 轻微流水感、轻微冗余、少量日期保留，均应 approve。
    """
        else:
            round_rule = """
    【当前轮次：第3轮及以后（收敛确认轮）】
    - 默认 approve。
    - 只有以下情况才允许 reject：
    1. 同一句/同一长分句无意义重复 3 次及以上；
    2. 大段按天流水账，明显不像总结；
    3. 明确存在重大事实冲突；
    4. 结构明显崩坏。
    - 如果只是还可以写得更紧凑、更像总结，一律 approve。
    """

        prompt = f"""
        你现在是【住院总医师】。请核查【待核查文书】中的诊疗经过。

        你的目标不是挑小毛病，而是找出**最值得进入讨论的一处高价值错误**。

        只有当问题同时满足以下三个条件时，才允许 reject：
        1. 错误明确；
        2. 明显影响“诊疗经过”的总结质量或评分；
        3. 可以通过一个短 patch 修复。

        以下情况必须 approve：
        - 单纯表达风格不同
        - 少量日期写法差异
        - 证据不足的怀疑
        - 轻微冗余但整体仍像总结
        - 某些治疗细节证据未检索到
        - 只是还能写得更精炼
        - 只是某句话不够像你习惯的总结风格

        {round_rule}

        【待核查文书】：
        <DRAFT_TO_VERIFY>
        {target_content}
        </DRAFT_TO_VERIFY>

        【参考证据】：
        <DATABASE_EVIDENCE>
        {evidence}
        </DATABASE_EVIDENCE>

        【按以下优先级核查】：

        1. 大模型崩溃/重复（最高优先级，高价值）：
        - 同一句话、同一长分句无意义重复 3 次及以上 -> reject

        2. 明显流水账（高价值）：
        - 大量出现“继续观察病情变化”“继观”“拟明日出院”“处理同前”等查房废话
        - 像按天记日记，而不是出院总结
        - 如果只是出现 1 句轻微废话，不要吹毛求疵；只有明显影响整体总结质量时才 reject

        3. 日记式排版（高价值）：
        - 频繁按具体日期逐日叙事，如“2020-10-10……2020-10-11……2020-10-12……”
        - 如果只是保留少量关键复查日期（如 CT 复查、手术日），这是合理的，不要反对

        4. 重大事实冲突（高价值）：
        - 文书写了明确治疗/手术/关键转归，但证据明确相反 -> reject
        - 如果证据只是没有提到，不要反对

        请只指出一个最重要问题。
        优先抓：重复崩溃、流水账、日记式排版、明确事实冲突。
        不要抓语句是否更优雅、是否还能再压缩一点这种问题。
        第2轮比第1轮更保守，第3轮及以后原则上默认 approve。

        field 固定为：
        COURSE = 诊疗经过（包括手术情况及日期）

        请严格输出 JSON。

        approve 输出：
        {{
        "decision": "approve",
        "field": "",
        "error_type": "",
        "bad_span": "",
        "evidence_quote": "",
        "fix_action": "keep",
        "suggested_rewrite": "",
        "append_text": "",
        "reason": ""
        }}

        reject 输出：
        {{
        "decision": "reject",
        "field": "COURSE",
        "error_type": "错误类型",
        "bad_span": "待核查文书中的错误片段",
        "evidence_quote": "证据中的关键原文；若为重复/流水账可引用待核查文书中的典型片段",
        "fix_action": "delete 或 replace",
        "suggested_rewrite": "替换后的短局部文本；若 delete 可留空",
        "append_text": "",
        "reason": "一句话说明为什么这是高价值错误"
        }}

        限制：
        - 只能指出一个问题
        - 如果证据不足，请 approve
        - 不要整段重写
        - suggested_rewrite 必须很短
        """
        return llm.generate(prompt, system_role="你是一名住院总医师，擅长病程摘要质控。"), "Agent2"




class Agent3_ExamExtractor:
    """专职负责提取特殊检查（器械检查）"""

    def extract_exams_from_text(self, llm, text_stream, adm_date):
        """【新增预处理】：从查房记录纯文本中抽取检查（器械检查）结论，并严格按日期输出JSON"""
        prompt = f"""
        任务：从以下【查房记录】中提取【检查结果】（如CT、超声、血管、心电图、磁共振、内窥镜、X线等器械检查的结论）。

        【查房记录片段】：
        {text_stream}

        【提取规则】：
        1. 仅提取【检查】。严禁提取【检验】（如血常规、尿常规、粪常规、生化、免疫、指标数值等）。
            **判断依据：查房记录中的“辅助检查”部分可能同时包含检查和检验，请仅提取检查部分。检验通常是“指标 数值”的格式，检查则通常是一段描述性的文本结论！！！（尿、粪常规是例外，属于检验。）**
            **检查**部分也可能出现数值，比如**动态心电图、平均心率、模拟导联**等等，这些**检查**的“指标 数值”与“检验”的差异表现在在其附近会有文本描述，比如“发生于、共计、有多少个、占比多少”之类的文本型描述，**请不要在提取检查时遗漏这些检查！**
            **一般情况下，【检查】的文本描述出现在【检验】结果之后，请严格按照定义提取【检查】部分：检验通常是“指标 数值”的格式，检查则是一段描述性的文本结论**
        2. 必须提取出该检查的项目名称和结论（或相关描述）。如果查房记录中有医生对该检查结论的扩充或对比描述（如“较前吸收”、“未见明显异常”），必须重点保留。
        3. 时间范围限制：仅提取 {adm_date} 之后（含当日）提及的检查数据。
        4.【核心日期判定规则（极其重要）】：查房记录的标题日期（如10-10查房）往往会包含前几天（如10-09）的检查结果。**你必须使用文段中该检查项目实际发生的具体日期作为 JSON 的 Key！** 绝对不能一律填成查房记录的标题日期。如果文本中明确写了如“2020-10-09 肺功能...”，Key必须是"2020-10-09"。如果遇到像“09.30”这种简写，请结合上下文补全为 YYYY-MM-DD 格式。只有在检查项前没有任何具体日期提示时，才使用查房记录当天的日期。

        【输出格式】：必须是严格的 JSON 字典，Key 为日期（格式 YYYY-MM-DD），Value 为提取到的检查结论字符串列表。
        例如（请注意一条查房记录里可能提取出不同日期的结果）：
        {{
            "2020-10-10":["胸部CT: 双肺感染，较前吸收", "心电图: 窦性心律，大致正常"],
            "2020-10-12":["腹部B超: 肝囊肿"]
        }}
        如果没有提取到任何符合要求的检查内容，请输出 {{}}。不要包含任何 markdown 标记。
        """
        res = llm.generate(prompt, system_role="你是一个细心的医疗数据提取员，严格按照要求只输出JSON字典。")
        try:
            # 安全提取 JSON
            res_clean = res.replace("```json", "").replace("```", "").strip()
            json_str = re.search(r"(\{.*\})", res_clean, re.DOTALL)
            if json_str:
                return json.loads(json_str.group(1))
            return {}
        except Exception as e:
            print(f"[Agent3 预处理] 从查房文本提取检查结论JSON解析失败: {e}\n模型原回复: {res[:300]}")
            return {}

    def run(self, llm, ward_round_src, exam_src, admin_data):
        adm_date = admin_data.get("入院时间", "未知")

        # 1. 预处理：只找查房记录里医生手写的检查及扩充结论
        extracted_text_exams = self.extract_exams_from_text(llm, ward_round_src, adm_date)

        # 2. 解析结构化检查报告 (将上游传来的文本流反向解析成字典)
        struct_exam_dict = {}
        if exam_src and exam_src.strip():
            for line in exam_src.split("\n"):
                if not line.strip(): continue
                # 按照之前组装的格式匹配： 日期：{date} | 检查项目：{project} | 结论：{conclusion}
                match = re.search(r"日期：(.*?)\s*\|\s*检查项目：(.*?)\s*\|\s*结论：(.*)", line)
                if match:
                    d_str = match.group(1).strip()
                    date_key = d_str[:10] if len(d_str) >= 10 else d_str
                    proj = match.group(2).strip()
                    conc = match.group(3).strip()
                    if date_key not in struct_exam_dict:
                        struct_exam_dict[date_key] = []
                    struct_exam_dict[date_key].append(f"{proj}：{conc}")

        # 3. Python 代码按日期合并：将预处理得到的文本检查与系统结构化字典合并
        all_dates = set(extracted_text_exams.keys()).union(set(struct_exam_dict.keys()))

        valid_dates =[]
        for d in all_dates:
            # 简单的日期过滤：去掉早于入院时间的无用数据
            if adm_date != "未知" and adm_date != "" and d < adm_date[:10]:
                continue
            valid_dates.append(d)

        valid_dates.sort() # 按时间先后排序

        if not valid_dates:
            return " " # 暂无相关特殊检查结果。

        # 4. 构造给最终生成的合并视图 (日期对齐)
        merged_prompts_lines =[]
        for d in valid_dates:
            text_items = extracted_text_exams.get(d,[])
            struct_items = struct_exam_dict.get(d,[])

            day_str = f"【{d}】\n"
            if text_items:
                day_str += f"  - 查房记录提及的检查及扩充结论: {', '.join(text_items)}\n"
            if struct_items:
                day_str += f"  - 系统结构化检查全量报告: {' | '.join(struct_items)}\n"

            merged_prompts_lines.append(day_str)

        merged_data_stream = "\n".join(merged_prompts_lines)

        prompt = f"""
        你是一名临床医生。请根据提供的病历数据，提取【特殊检查】。

        【输入数据】：
        【已按日期对齐的检查数据】：
        {merged_data_stream}

        检查和检验【定义】：提取**检查**结果。**检验和检查的判断区分依据为：检验是指标：数值的格式，检查则是一段文本（尿、粪常规是例外，属于检验部分）！！**

        **严格执行以下提取步骤**：
        1. 请将同一天的“查房记录提及”与“系统结构化报告”进行融合去重。
        2. **最核心要求**：如果“查房记录”中有对某项检查的进一步扩充（例如写了“较前吸收”、“未见明显异常”），请**优先以查房记录的结论为主**来补充结构化数据。
        3. 不要使用 Markdown 列表或分级标题！不要换行过多！
           请使用**紧凑的文本段落**格式，按日期依次描述。例如：
           "2020-10-10 胸部CT：双肺多发斑片影，较前轻度吸收。 2020-10-12 腹部B超：肝实质回声密集；心电图：窦性心律。"
        4. **过滤规则（纯净度）**：请根据【定义】仅保留“检查”。严禁在结果中出现任何检验指标（如白细胞、转氨酶、血尿粪常规等化验）。
        5. **禁止废话**：不要包含多余的分析性文字，直接列出客观的检查项目和结论。

        请输出一段紧凑的纯文本字符串，直接作为“特殊检查”的内容。不要包含字段名，不要输出JSON结构。
        """
        return llm.generate(prompt, system_role="你是一个细心的医疗检查数据提取员。")

    def vote(self, llm, summary: dict, evidence: str, round_idx: int = 0, max_loops: int = 5) -> Tuple[str, str]:
        target_content = f"特殊检查：{summary.get('特殊检查（包括X线、心电图、内窥镜、同位素等检查及日期）')}"

        if round_idx <= 0:
            round_rule = """
    【当前轮次：第1轮（初步纠错轮）】
    - 可以抓明显高价值问题：明确事实冲突、明显检验混入特殊检查字段、大段分类污染。
    - 但不要因为个别项目顺序、措辞略不同而 reject。
    """
        elif round_idx == 1:
            round_rule = """
    【当前轮次：第2轮（严格复核轮）】
    - 必须比第1轮更保守。
    - 只有当“字段纯度被明显破坏”或“检查结论与证据直接冲突”时，才允许 reject。
    - 少量轻微混入、个别轻度不纯，一律 approve。
    """
        else:
            round_rule = """
    【当前轮次：第3轮及以后（收敛确认轮）】
    - 默认 approve。
    - 只有以下情况才允许 reject：
    1. 同一日期同一检查项目的结论与证据直接矛盾；
    2. 特殊检查字段中明显混入多条检验内容，已经不再像检查总结；
    3. 存在大段无关化验内容污染字段。
    - 若只是轻微不纯、措辞不同、顺序不同，一律 approve。
    """

        prompt = f"""
    你现在是【科室质控主任】。请核查【待核查文书】中的特殊检查字段。

    你的目标不是吹毛求疵，而是找出**最值得进入讨论的一处高价值错误**。

    只有当问题同时满足以下三个条件时，才允许 reject：
    1. 错误明确；
    2. 明显影响“特殊检查”字段质量或评分；
    3. 可以通过短 patch 修复。

    以下情况必须 approve：
    - 证据里没检索到某项检查
    - 检查结论表述顺序不同、措辞略不同
    - 少量轻微混入但不影响整体字段纯度
    - 风格问题、标点问题
    - 只是还能写得更规整
    - 只是个别项目呈现方式不同

    {round_rule}

    【待核查文书】：
    <DRAFT_TO_VERIFY>
    {target_content}
    </DRAFT_TO_VERIFY>

    【参考证据】：
    <DATABASE_EVIDENCE>
    {evidence}
    </DATABASE_EVIDENCE>

    【按以下优先级核查】：

    1. 明确事实冲突（高价值）：
    - 同一日期、同一检查项目，证据结论与文书明显相反 -> reject
    - 如果证据里没有该日期对应检查，不要反对

    2. 分类纯净度（高价值）：
    - 特殊检查应该以 CT / MRI / 超声 / 心电图 / 内镜 / 肺功能等器械检查结论为主
    - 若只混入 0~2 个零星检验项，可容忍，approve
    - 若明显混入 3 个及以上检验指标/化验内容，导致字段不再像“检查总结” -> reject

    3. 大段无关检验混入（高价值）：
    - 若把血常规、生化、凝血、免疫、尿粪常规等大量化验内容塞进来 -> reject

    请注意：
    - 特殊检查允许是一段检查结论文本
    - 不要因为个别项目措辞不同就反对
    - 只能指出一个最重要问题
    - 第2轮比第1轮更保守，第3轮及以后原则上默认 approve

    field 固定为：
    EXAMS = 特殊检查（包括X线、心电图、内窥镜、同位素等检查及日期）

    请严格输出 JSON。

    approve 输出：
    {{
    "decision": "approve",
    "field": "",
    "error_type": "",
    "bad_span": "",
    "evidence_quote": "",
    "fix_action": "keep",
    "suggested_rewrite": "",
    "append_text": "",
    "reason": ""
    }}

    reject 输出：
    {{
    "decision": "reject",
    "field": "EXAMS",
    "error_type": "错误类型",
    "bad_span": "待核查文书中的错误片段",
    "evidence_quote": "证据中的关键原文；若为分类错误可引用混入片段",
    "fix_action": "delete 或 replace",
    "suggested_rewrite": "修正后的短局部文本；若 delete 可留空",
    "append_text": "",
    "reason": "一句话说明为什么这是高价值错误"
    }}

    限制：
    - 只能指出一个问题
    - 如果证据不足，请 approve
    - 不要整段重写
    - suggested_rewrite 必须很短
    """
        return llm.generate(prompt, system_role="你是一名影像与检查结果质控主任。"), "Agent3"




class Agent4_DataClerk:
    def extract_labs_from_text(self, llm, text_stream, adm_date, dis_date):
        """【新增预处理】：从查房记录纯文本中抽取带有箭头、阴阳性的检验指标，并严格按日期输出JSON"""
        prompt = f"""
        任务：从以下【查房记录】中提取【检验结果】（化验指标,包含粪常规、尿常规以及其他格式为指标:数值的）。

        【查房记录片段】：
        {text_stream}

        【提取规则】：
        1. 仅提取【检验】（如免疫检验报告、血尿粪常规、生化、凝血、免疫、核酸、乙型肝炎等）的所有内容。严禁提取【检查】（如CT、超声、心电图、磁共振等）。
            **检验和检查的判断区分依据为：检验是指标：数值的格式，检查则是一段文本（尿、粪常规是例外，属于检验部分）**
        2. **若有箭头和定性描述，必须保留上下箭头（↑、↓）以及文字定性描述（如：阴性、阳性、正常）**。
        3. 必须提取出该指标的数值和单位（如果有）。如果指标有中英文名，都要保留，如“白细胞计数(WBC)”。
        4. 时间范围限制：仅提取 {adm_date} 到 {dis_date} 期间的数据（包含这两天）。
        5.【核心日期判定规则（极其重要）】：医生在查房记录（如10-10查房）中经常会复盘前几天（如10-09，或09.30门诊）的检验结果。**你必须使用文段中各项化验实际出结果的具体日期作为 JSON 的 Key！** 绝对不能将所有的化验都归入查房记录的标题日期中。如果遇到“09.30门诊查血常规”这种简写，请结合入院年份补全为 YYYY-MM-DD 格式。只有在化验项前没有任何时间提示时，才使用查房当天的日期。

        【输出格式】：必须是严格的 JSON 字典，Key 为日期（格式 YYYY-MM-DD），Value 为提取到的指标字符串列表。
        例如（请注意一条查房记录里可能提取出不同日期的结果）：
        {{
            "2020-10-10":["白细胞计数(WBC) 7.89 ↑", "淋巴细胞绝对值(LYM#) 1.4 ↑", "尿常规正常", "新冠核酸(阴性)"],
            "2020-10-12": ["钾 3.5 mmol/L"]
        }}
        如果没有提取到任何符合要求的检验内容，请输出 {{}}。不要包含任何 markdown 标记。
        """
        res = llm.generate(prompt, system_role="你是一个细心的医疗数据提取员，严格按照要求只输出JSON字典。")
        try:
            # 安全提取 JSON
            res_clean = res.replace("```json", "").replace("```", "").strip()
            json_str = re.search(r"(\{.*\})", res_clean, re.DOTALL)
            if json_str:
                return json.loads(json_str.group(1))
            return {}
        except Exception as e:
            print(f"      [Agent4 预处理] 从查房文本提取化验指标JSON解析失败: {e}\n模型原回复: {res[:50]}")
            return {}


    def run(self, llm, text_stream, lab_db_dict, admin_data):
        adm_date = admin_data.get("入院时间", "未知")
        dis_date = admin_data.get("出院时间", "未知")

        # 1. 预处理：只找带有箭头的异常值描述
        extracted_text_labs = self.extract_labs_from_text(llm, text_stream, adm_date, dis_date)

        # 2. Python 代码按日期合并：将预处理得到的文本指标与系统结构化字典合并
        all_dates = set(extracted_text_labs.keys()).union(set(lab_db_dict.keys()))

        valid_dates =[]
        for d in all_dates:
            # 简单的日期过滤：去掉早于入院时间的无用数据
            if adm_date != "未知" and d < adm_date[:10]:
                continue
            if dis_date != "未知" and dis_date[:10] != "" and d > dis_date[:10]:
                continue
            valid_dates.append(d)

        valid_dates.sort() # 按时间先后排序

        if not valid_dates:
            return "暂无相关检验结果。"

        # 3. 构造给最终生成的合并视图
        merged_prompts_lines =[]
        for d in valid_dates:
            text_items = extracted_text_labs.get(d,[])
            struct_items = lab_db_dict.get(d,[])

            day_str = f"【{d}】\n"
            if text_items:
                day_str += f"  - 查房记录提及的异常指标/定性描述 (重点保留箭头): {', '.join(text_items)}\n"
            if struct_items:
                day_str += f"  - 系统结构化全量数值: {' | '.join(struct_items)}\n"

            merged_prompts_lines.append(day_str)

        merged_data_stream = "\n".join(merged_prompts_lines)

        # 4. 最终总结生成

        prompt = f"""
        任务：生成出院小结中的【检验结果】段落。

        【输入数据】：
        【已按日期对齐的检验数据】：
        {merged_data_stream}

        【严格要求】：
        1. 请将同一天的“查房记录提及”与“系统结构化数据”进行融合。
        2. **最核心要求**：必须使用“查房记录提及”中的上下箭头（↑/↓）和定性描述（阴性/阳性）来补充结构化数据中缺失的箭头。如果全量数据中有某项指标，但查房记录里没给箭头，则直接写数值和英文单位。
        3. 不要使用 Markdown 列表或分级标题！不要换行过多！
           请使用**紧凑的文本段落**格式，类似于：
           "2020-10-10 血常规：血红蛋白(HGB) 130g/L，... 白蛋白 39.6g/L ↓... 粪常规：颜色 黄，性状 软 "
           如果是同一天的多个化验，合并在一起描述。
        4. **禁止废话**：不要写“提示可能存在...”、“建议随访...”等分析性文字，只列客观结果。
        5. **检验和检查的分类**：检验是“指标 数值”格式（尿、粪常规除外，属于检验）。严禁在结果中出现任何关于CT、MRI、B超、心电图的检查结果。

        请输出一段紧凑的纯文本字符串，直接作为“检验结果”的内容。
        """
        return llm.generate(prompt, system_role="你是一个检验科数据录入员，负责将合并的数据梳理成连贯的文字段落。")

    def vote(self, llm, summary: dict, evidence: str, tail_hint: str = "", round_idx: int = 0, max_loops: int = 5) -> Tuple[str, str]:
        target_content = f"检验结果：{summary.get('检验结果（包括入院和出院时主要检验情况及日期）', '')}"

        if round_idx <= 0:
            round_rule = """
    【当前轮次：第1轮（初步纠错轮）】
    - 可以抓以下明显高价值问题：
    1. 检查/检验混栏；
    2. 尾部缺失（missing_tail）；
    3. 明显格式崩溃/重复；
    4. 明确数值或定性冲突。
    - 但不要因为顺序不同、压缩方式不同、个别单位写法不同而 reject。
    """
        elif round_idx == 1:
            round_rule = """
    【当前轮次：第2轮（严格复核轮）】
    - 必须比第1轮更保守。
    - append 只应用于“尾部明显缺失且证据明确”的情况。
    - 如果只是疑似少了一点内容、但不够明确，请 approve。
    - 如果只是轻微格式不完美、轻微不完整，请 approve。
    """
        else:
            round_rule = """
    【当前轮次：第3轮及以后（收敛确认轮）】
    - 默认 approve。
    - 只有以下情况才允许 reject：
    1. 明显检查/检验混栏；
    2. 证据非常明确的 missing_tail；
    3. 明显格式崩溃/无意义重复；
    4. 同一日期同一指标的明确相反结果。
    - 除此之外一律 approve。
    - 尤其不要因为“似乎还能补一点”“似乎还能写更完整”而 reject。
    """

        prompt = f"""
    你现在是【检验科主任】。请核对【待核查检验结果】。

    你的目标不是挑小毛病，而是找出**最值得进入讨论的一处高价值错误**。

    只有当问题同时满足以下三个条件时，才允许 reject：
    1. 错误明确；
    2. 明显影响“检验结果”字段质量或评分；
    3. 可以通过一个短 patch 修复。

    以下情况必须 approve：
    - 证据没检索到某张化验单
    - 某项指标在文书里存在，但证据没检到
    - 风格不同、顺序不同、轻微措辞差异
    - 个别数值单位写法差异但意思未明显错误
    - 证据不足的怀疑
    - 只是还能补得更完整
    - 只是你主观觉得还可以写得更好

    {round_rule}

    【待核查检验结果】：
    <DRAFT_TO_VERIFY>
    {target_content}
    </DRAFT_TO_VERIFY>

    【参考证据】：
    <DATABASE_EVIDENCE>
    {evidence}
    </DATABASE_EVIDENCE>

    【额外辅助判断信息】：
    <TAIL_HINT>
    {tail_hint}
    </TAIL_HINT>

    【按以下优先级核查】：

    1. 高价值错误：检查/检验混栏
    - 如果检验字段中混入 CT / B超 / MRI / 心电图 / 超声 / 肺功能 等器械检查结论 -> reject
    - 这是高价值错误，优先级很高

    2. 高价值错误：尾部缺失 / 截断
    - 如果草稿前半段大体正确，但明显只写到某个日期，
    而证据明确显示后面还有新的检验日期/检验结果，
    且这些后续内容没有出现在草稿中 -> reject
    - 此时必须优先：
    error_type = "missing_tail"
    fix_action = "append"
    - append_text 只写新增的缺失尾部，不要重写前文

    3. 高价值错误：明显格式崩溃/重复
    - 若出现明显重复拼接、无意义重复、结构混乱，明显影响字段质量 -> reject

    4. 高价值错误：明确数值或定性冲突
    - 当证据明确显示某一日期某一检验结果与文书相反时 -> reject
    - 若证据只是没检到，不要反对

    5. 不要抓的低价值问题
    - 顺序不同
    - 轻微压缩程度不同
    - 单位写法轻微差异
    - 你觉得还能“写得更好”的主观意见
    - 证据不足的猜测

    特别提醒：
    - 若证据明确有 ↑/↓，文书不应把它写反
    - 若文书自己多保留了箭头，而证据没检到该项，不要轻易反对
    - 只能指出一个最重要问题
    - 优先抓：混栏、missing_tail、明显冲突、明显崩溃
    - 不要吹毛求疵
    - 第2轮比第1轮更保守，第3轮及以后原则上默认 approve

    field 固定为：
    LABS = 检验结果（包括入院和出院时主要检验情况及日期）

    请严格输出 JSON。

    approve 输出：
    {{
    "decision": "approve",
    "field": "",
    "error_type": "",
    "bad_span": "",
    "evidence_quote": "",
    "fix_action": "keep",
    "suggested_rewrite": "",
    "append_text": "",
    "reason": ""
    }}

    reject 输出：
    {{
    "decision": "reject",
    "field": "LABS",
    "error_type": "错误类型",
    "bad_span": "待核查文书中的错误片段；若为尾部缺失可写“检验结果末尾缺失”",
    "evidence_quote": "证据中的关键原文",
    "fix_action": "delete 或 replace 或 append",
    "suggested_rewrite": "若 fix_action=replace，则填写替换后的短局部文本；否则留空",
    "append_text": "若 fix_action=append，则这里只填写需要追加的缺失尾部；否则留空",
    "reason": "一句话说明为什么这是高价值错误"
    }}

    限制：
    - 只能指出一个最重要问题
    - 如果证据不足，请 approve
    - 如果是尾部缺失，请优先使用 append
    - 不要整段重写
    - append_text 必须尽量短
    - suggested_rewrite 必须尽量短
    """
        return llm.generate(prompt, system_role="你是一名检验结果质控主任。"), "Agent4"





class Agent5_Judge:
    def __init__(self, llm):
        self.llm = llm

    def _safe_parse_json(self, text: str) -> dict:
        """
        尝试从模型输出中解析 JSON。
        失败时返回空 dict。
        """
        if not text:
            return {}

        text = text.strip()

        # 去掉 markdown 代码块
        text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^```\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        # 先直接解析
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        # 再尝试截取第一个 {...}
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            json_str = match.group(0)
            try:
                obj = json.loads(json_str)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass

        return {}

    def refine(self,
            draft_summary: Dict[str, Any],
            comments: List[Dict[str, Any]],
            evidence: str,
            allowed_fields: set,
            key_mapping: Dict[str, str],
            reverse_mapping: Dict[str, str],
            round_idx: int = 0,
            max_loops: int = 5) -> Tuple[List[Dict[str, Any]], int]:

        target_snippet = {}
        valid_short_keys = set()

        for long_k in allowed_fields:
            if long_k in draft_summary and long_k in reverse_mapping:
                target_snippet[long_k] = draft_summary.get(long_k, "")
                valid_short_keys.add(reverse_mapping[long_k])

        filtered_comments = []
        for item in comments:
            field = str(item.get("field", "")).strip()
            if field in valid_short_keys:
                filtered_comments.append({
                    "agent": item.get("agent", ""),
                    "field": field,
                    "error_type": item.get("error_type", ""),
                    "bad_span": item.get("bad_span", ""),
                    "evidence_quote": item.get("evidence_quote", ""),
                    "fix_action": item.get("fix_action", ""),
                    "suggested_rewrite": item.get("suggested_rewrite", ""),
                    "append_text": item.get("append_text", ""),
                    "reason": item.get("reason", "")
                })

        if not filtered_comments:
            print("     [Judge] 没有与本轮允许字段对应的 objections，跳过修订。")
            return [], 0

        round_policy = get_round_policy(round_idx, max_loops)

        if round_idx == 0:
            extra_round_rule = """
            【当前轮次规则：第1轮（初步纠错轮）】
            - 可以处理明显高价值错误
            - 允许 delete / replace / append
            - 但仍然必须遵守最小修改原则
            - 最多输出 2 条 patch
            """
        elif round_idx == 1:
            extra_round_rule = """
            【当前轮次规则：第2轮（严格复核轮）】
            - 只处理证据更明确、价值更高的问题
            - append 必须极其谨慎，原则上仅用于“尾部明显缺失”的补充
            - 同一轮最多输出 1 条 patch
            - 如果只是可以优化、而不是必须修正，请输出空 patches
            """
        else:
            extra_round_rule = """
            【当前轮次规则：第3轮及以后（收敛确认轮）】
            - 默认不改
            - 只有当 objection 属于非常明确的严重错误，才允许 patch
            - 禁止 append
            - replace 必须是极短的局部替换
            - delete 只能删除明确错误片段
            - 同一轮最多输出 1 条 patch
            - 宁可漏掉一般问题，也不要误改
            """

        refine_prompt = f"""
        你现在是【医疗文书质控裁决官】。

        你的任务不是尽量修改文书，而是：
        1. 先判断 objections 是否真的值得受理；
        2. 只有当 objection 属于高价值错误、证据明确、且能用短 patch 修复时，才输出 patch；
        3. 否则输出空 patches。

        【当前待修订内容】
        <TARGET_SNIPPET>
        {json.dumps(target_snippet, ensure_ascii=False, indent=2)}
        </TARGET_SNIPPET>

        【允许修改的字段】
        <ALLOWED_SHORT_KEYS>
        {json.dumps(list(valid_short_keys), ensure_ascii=False)}
        </ALLOWED_SHORT_KEYS>

        【结构化反对意见】
        <OBJECTIONS>
        {json.dumps(filtered_comments, ensure_ascii=False, indent=2)}
        </OBJECTIONS>

        【相关证据】
        <EVIDENCE>
        {evidence}
        </EVIDENCE>

        {extra_round_rule}

        请严格遵守以下规则：

        一、受理门槛（非常重要）
        只有当 objection 同时满足以下条件时，才允许生成 patch：
        1. 证据明确，或字段结构错误非常明显；
        2. 问题属于高价值错误，会明显影响字段质量或最终评分；
        3. 可以通过很短的 delete / replace / append patch 修复。

        以下情况不要生成 patch：
        - 风格润色
        - 轻微措辞优化
        - 标点问题
        - 轻微冗余
        - 证据不足的怀疑
        - 需要整段重写才能修好的问题
        - 低价值问题
        - 只是“还能写得更好”

        二、你只能修改 TARGET_SNIPPET 中已有字段，不能新增字段，不能删除字段。
        三、你只能处理 OBJECTIONS 中明确指出的问题。
        四、你必须输出 patches，而不是输出完整 summary。
        五、patch 的 fix_action 只允许：
        - delete
        - replace
        - append

        六、最小修改原则
        - delete：删除 bad_span 对应的问题内容
        - replace：只替换局部，不要重写整段
        - append：只补充非常短、且证据明确支持的关键信息

        七、特别规则
        - 如果 field == "LABS" 且 error_type == "missing_tail" 且 fix_action == "append"
        - 说明前半段大体正确，只是尾部缺失
        - 对这种情况，你应优先保留前文，只输出 append patch
        - append_text 中只写新增尾部，不要重复前文，不要重写整段

        八、冲突处理原则
        - 如果多个 objection 里既有高价值、又有低价值，优先保留高价值的那个
        - 同一字段尽量只输出 1 条最有把握、最短、最值得修改的 patch
        - 宁可少改，也不要乱改

        九、输出要求
        只输出一个 JSON，格式必须为：

        {{
        "patches": [
            {{
            "field": "字段短键",
            "fix_action": "delete 或 replace 或 append",
            "bad_span": "需要删除/替换的原片段，append 时可为空",
            "suggested_rewrite": "当 fix_action=replace 时填写；否则留空",
            "append_text": "当 fix_action=append 时填写；否则留空",
            "reason": "一句话说明"
            }}
        ]
        }}

        - 不要输出解释
        - 不要输出 markdown
        - 不要输出额外文本
        - 如果没有值得受理的高价值修改，输出：{{"patches": []}}
        """

        try:
            res = self.llm.generate(
                refine_prompt,
                system_role="你是一名严格受指令控制的医疗文书质控修订专家。"
            )

            if isinstance(res, tuple):
                res_text = res[0]
            else:
                res_text = res

            parsed = self._safe_parse_json(res_text)
            if not parsed or not isinstance(parsed, dict):
                print(f"     [Judge] Patch 生成失败：LLM 返回的不是合法 JSON。内容片段: {str(res_text)[:80]}...")
                return [], 0

            raw_patches = parsed.get("patches", [])
            if not isinstance(raw_patches, list):
                print("     [Judge] Patch 生成失败：patches 不是列表。")
                return [], 0

            safe_patches = []
            for p in raw_patches:
                if not isinstance(p, dict):
                    continue

                short_k = str(p.get("field", "")).strip()
                fix_action = str(p.get("fix_action", "")).strip().lower()

                if short_k not in key_mapping:
                    continue

                long_k = key_mapping[short_k]
                if long_k not in allowed_fields or long_k not in draft_summary:
                    continue

                if fix_action not in {"delete", "replace", "append"}:
                    continue

                safe_patch = {
                    "field": short_k,
                    "fix_action": fix_action,
                    "bad_span": str(p.get("bad_span", "")).strip(),
                    "suggested_rewrite": str(p.get("suggested_rewrite", "")).strip(),
                    "append_text": str(p.get("append_text", "")).strip(),
                    "reason": str(p.get("reason", "")).strip()
                }

                # 基础合法性控制
                if fix_action == "replace" and not safe_patch["suggested_rewrite"]:
                    continue
                if fix_action == "append" and not safe_patch["append_text"]:
                    continue
                if fix_action == "delete" and not safe_patch["bad_span"]:
                    continue

                # 新增：按轮次做二次保守过滤
                if not patch_allowed_in_round(safe_patch, round_idx, max_loops):
                    continue

                safe_patches.append(safe_patch)

            # 新增：后期轮次只保留极少量 patch
            safe_patches = safe_patches[:round_policy["max_patches"]]

            if safe_patches:
                print(f"     [Judge] 已生成 {len(safe_patches)} 条安全 patches")
            else:
                print("     [Judge] LLM 返回了 JSON，但没有合法 patch。")

            return safe_patches, len(safe_patches)

        except Exception as e:
            print(f"     [Judge] Patch 生成失败：{e}")
            return [], 0




def extract_all_dates_from_text(text: str) -> List[str]:
    if not text:
        return []
    found = re.findall(r'\d{4}-\d{2}-\d{2}', str(text))
    # 去重并保持顺序
    seen = set()
    ordered = []
    for d in found:
        if d not in seen:
            seen.add(d)
            ordered.append(d)
    return ordered


def extract_last_date_from_text(text: str) -> str:
    dates = extract_all_dates_from_text(text)
    if not dates:
        return ""
    return max(dates)


def _truncate_text(text: str, max_chars: int) -> str:
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...(以下内容已截断)"


def merge_hits_by_source_record(raw_hits: List[Dict[str, Any]], max_chunks_per_record: int = 3):
    """
    将多个 query 命中的 chunk：
    1. 按 source_record_id 聚合
    2. 同父记录下 chunk 去重
    3. 避免同一 full_text 重复出现多次
    """
    grouped = {}
    no_parent_counter = 0

    for hit in raw_hits:
        source_record_id = hit.get("source_record_id")
        if source_record_id is None:
            # 兼容旧表/无父记录场景
            source_record_id = f"NO_PARENT::{no_parent_counter}::{hit.get('content', '')[:50]}"
            no_parent_counter += 1

        if source_record_id not in grouped:
            grouped[source_record_id] = {
                "source_record_id": hit.get("source_record_id"),
                "source_name": hit.get("source_name", ""),
                "source_type": hit.get("source_type", ""),
                "record_time": hit.get("record_time", ""),
                "title": hit.get("title", ""),
                "full_text": hit.get("full_text", "") or "",
                "matched_chunks": [],
                "best_score": float(hit.get("score", 0.0)),
                "all_dates": set()
            }

        pkg = grouped[source_record_id]
        pkg["best_score"] = max(pkg["best_score"], float(hit.get("score", 0.0)))

        chunk_key = (
            hit.get("chunk_index"),
            hit.get("chunk_type"),
            (hit.get("chunk_text", "") or "").strip()
        )

        exists = any(
            (
                c.get("chunk_index"),
                c.get("chunk_type"),
                (c.get("chunk_text", "") or "").strip()
            ) == chunk_key
            for c in pkg["matched_chunks"]
        )
        if exists:
            continue

        chunk_obj = {
            "chunk_id": hit.get("chunk_id"),
            "chunk_type": hit.get("chunk_type", ""),
            "chunk_index": hit.get("chunk_index", 0),
            "anchor_date": hit.get("anchor_date", ""),
            "record_time": hit.get("record_time", ""),
            "score": float(hit.get("score", 0.0)),
            "chunk_text": hit.get("chunk_text", "") or hit.get("content", "")
        }
        pkg["matched_chunks"].append(chunk_obj)

        for d in extract_all_dates_from_text(chunk_obj["chunk_text"]):
            pkg["all_dates"].add(d)
        if chunk_obj.get("anchor_date"):
            pkg["all_dates"].add(chunk_obj["anchor_date"])
        if pkg.get("record_time"):
            rt = str(pkg["record_time"])[:10]
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", rt):
                pkg["all_dates"].add(rt)

    # 每个父记录内部 chunk 按得分排序，并截断
    packages = []
    for pkg in grouped.values():
        pkg["matched_chunks"] = sorted(
            pkg["matched_chunks"],
            key=lambda x: (x.get("score", 0.0), x.get("chunk_index", 0)),
            reverse=True
        )[:max_chunks_per_record]

        pkg["all_dates"] = sorted([d for d in pkg["all_dates"] if d])
        packages.append(pkg)

    # 父记录按最高分、日期排序
    packages = sorted(
        packages,
        key=lambda x: (x.get("best_score", 0.0), x.get("record_time", "")),
        reverse=True
    )
    return packages


def format_evidence_package(
    agent_name: str,
    search_queries: List[str],
    raw_hits: List[Dict[str, Any]],
    max_records: int = 4,
    max_chunks_per_record: int = 3,
    max_fulltext_chars: int = 2200
) -> Dict[str, Any]:
    """
    输出：
    1. packages: 结构化证据包
    2. formatted_text: 给 vote / judge 的文字版证据
    """
    merged_packages = merge_hits_by_source_record(
        raw_hits,
        max_chunks_per_record=max_chunks_per_record
    )[:max_records]

    lines = []
    lines.append(f"【{agent_name} 检索证据包】")
    if search_queries:
        lines.append("【查询语句】")
        for q in search_queries:
            lines.append(f"- {q}")

    if not merged_packages:
        lines.append("【检索结果】未检索到有效证据。")
        return {
            "agent": agent_name,
            "queries": search_queries,
            "packages": [],
            "formatted_text": "\n".join(lines),
            "latest_evidence_date": ""
        }

    all_dates = set()

    for i, pkg in enumerate(merged_packages, start=1):
        lines.append("")
        lines.append(f"【证据包 {i}】")
        lines.append(f"来源：{pkg.get('source_name', '')}")
        lines.append(f"类型：{pkg.get('source_type', '')}")
        lines.append(f"日期：{pkg.get('record_time', '')}")
        lines.append(f"标题：{pkg.get('title', '')}")
        lines.append(f"source_record_id：{pkg.get('source_record_id', '')}")
        lines.append(f"最高相似度：{pkg.get('best_score', 0.0):.4f}")

        if pkg.get("all_dates"):
            lines.append(f"证据中涉及日期：{', '.join(pkg['all_dates'])}")
            all_dates.update(pkg["all_dates"])

        lines.append("【命中片段】")
        for chunk in pkg.get("matched_chunks", []):
            chunk_date = chunk.get("anchor_date") or chunk.get("record_time", "")
            lines.append(
                f"- [score={chunk.get('score', 0.0):.4f} | chunk_type={chunk.get('chunk_type', '')} | date={chunk_date}]"
            )
            lines.append(f"  {chunk.get('chunk_text', '')}")

        full_text = pkg.get("full_text", "") or ""
        if full_text:
            lines.append("【完整原文】")
            lines.append(_truncate_text(full_text, max_fulltext_chars))

    latest_evidence_date = max(all_dates) if all_dates else ""
    return {
        "agent": agent_name,
        "queries": search_queries,
        "packages": merged_packages,
        "formatted_text": "\n".join(lines),
        "latest_evidence_date": latest_evidence_date
    }


def build_agent4_tail_hint(summary: dict, evidence_package: Dict[str, Any]) -> str:
    """
    给 Agent4.vote 的附加提示：
    - 当前草稿最后一个日期
    - 证据里最晚日期
    - 若草稿没有覆盖到最后日期，提示它优先考虑 missing_tail + append
    """
    draft_text = summary.get("检验结果（包括入院和出院时主要检验情况及日期）", "") or ""
    draft_last_date = extract_last_date_from_text(draft_text)

    latest_evidence_date = ""
    if evidence_package:
        latest_evidence_date = evidence_package.get("latest_evidence_date", "") or ""

    hint_lines = []
    hint_lines.append("【尾部缺失辅助判断】")
    hint_lines.append(f"当前草稿中最后一个日期：{draft_last_date or '未识别到'}")
    hint_lines.append(f"检索证据中的最晚日期：{latest_evidence_date or '未识别到'}")

    if draft_last_date and latest_evidence_date and draft_last_date < latest_evidence_date:
        hint_lines.append(
            "如果证据明确显示草稿最后日期之后还有新的检验结果，而草稿未覆盖，"
            "请优先判断为 missing_tail，并使用 append，而不是整段 replace。"
        )
    else:
        hint_lines.append(
            "如果没有证据表明存在草稿尾部缺失，请不要因为日期更多就贸然反对。"
        )

    return "\n".join(hint_lines)



def safe_parse_vote_json(text: str) -> dict:
    """
    尝试从模型返回文本中提取并解析 JSON。
    如果解析失败，返回一个默认 approve 结构，避免主流程崩掉。
    """
    default_obj = {
        "decision": "approve",
        "field": "",
        "error_type": "",
        "bad_span": "",
        "evidence_quote": "",
        "fix_action": "keep",
        "suggested_rewrite": "",
        "append_text": "",
        "reason": ""
    }

    if not text:
        return default_obj.copy()

    text = text.strip()

    # 去掉 markdown 代码块
    text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    def normalize_obj(obj: dict) -> dict:
        return {
            "decision": str(obj.get("decision", "approve")).strip().lower(),
            "field": str(obj.get("field", "")).strip(),
            "error_type": str(obj.get("error_type", "")).strip(),
            "bad_span": str(obj.get("bad_span", "")).strip(),
            "evidence_quote": str(obj.get("evidence_quote", "")).strip(),
            "fix_action": str(obj.get("fix_action", "keep")).strip().lower(),
            "suggested_rewrite": str(obj.get("suggested_rewrite", "")).strip(),
            "append_text": str(obj.get("append_text", "")).strip(),
            "reason": str(obj.get("reason", "")).strip()
        }

    # 尝试直接解析
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return normalize_obj(obj)
    except Exception:
        pass

    # 尝试从返回文本中截取第一个 {...}
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        json_str = match.group(0)
        try:
            obj = json.loads(json_str)
            if isinstance(obj, dict):
                return normalize_obj(obj)
        except Exception:
            pass

    # 兜底：如果解析失败，默认视为 approve
    failed_obj = default_obj.copy()
    failed_obj["reason"] = f"无法解析投票结果，原始输出: {text[:200]}"
    return failed_obj

def smart_append_text(old_text: str, append_text: str) -> str:
    """
    将 append_text 追加到 old_text 后面，并尽量避免重复拼接。
    """
    old_text = (old_text or "").strip()
    append_text = (append_text or "").strip()

    if not append_text:
        return old_text
    if not old_text:
        return append_text

    # 如果新内容已经完整包含在旧内容里，就不重复追加
    if append_text in old_text:
        return old_text

    # 找最大重叠：old_text 的后缀 与 append_text 的前缀
    max_overlap = min(len(old_text), len(append_text), 300)
    overlap_len = 0
    for k in range(max_overlap, 0, -1):
        if old_text[-k:] == append_text[:k]:
            overlap_len = k
            break

    remain = append_text[overlap_len:].strip()
    if not remain:
        return old_text

    sep = "" if old_text.endswith(("。", "；", "：", "\n")) else "\n"
    return old_text + sep + remain

def get_round_policy(round_idx: int, max_loops: int) -> Dict[str, Any]:
    """
    多轮递进保守策略：
    - 第1轮：相对宽一些，只修明显高价值错误
    - 第2轮：更严格，要求证据更明确
    - 第3轮及以后：只允许极高价值、极明确的问题进入修改
    """
    if round_idx <= 0:
        return {
            "label": "round1",
            "require_evidence_for_replace": False,
            "require_evidence_for_append": True,
            "allow_append": True,
            "allow_delete": True,
            "allow_replace": True,
            "critical_only": False,
            "max_patches": 2
        }
    elif round_idx == 1:
        return {
            "label": "round2",
            "require_evidence_for_replace": True,
            "require_evidence_for_append": True,
            "allow_append": True,   # 但后面会对 append 再做类型限制
            "allow_delete": True,
            "allow_replace": True,
            "critical_only": True,
            "max_patches": 1
        }
    else:
        return {
            "label": f"round{round_idx + 1}",
            "require_evidence_for_replace": True,
            "require_evidence_for_append": True,
            "allow_append": False,  # 第3轮及以后禁止 append，避免越改越长
            "allow_delete": True,
            "allow_replace": True,
            "critical_only": True,
            "max_patches": 1
        }


def is_self_evident_error(error_type: str) -> bool:
    """
    一些错误即使没有检索证据，也可能直接从文本本身看出来。
    这些错误允许在后期轮次继续保留少量修改机会。
    """
    self_evident_types = {
        "repetition",
        "format_collapse",
        "daily_log_style",
        "mixed_field",
        "mixed_exam_into_labs",
        "mixed_lab_into_exams",
        "date_order_error",
        "duplicate_content",
        "structure_error",
        "missing_tail"
    }
    return str(error_type or "").strip().lower() in self_evident_types


def is_critical_error(error_type: str, field: str, fix_action: str) -> bool:
    """
    后期轮次只允许“高价值/致命型”问题进入修改。
    """
    et = str(error_type or "").strip().lower()
    field = str(field or "").strip()
    fix_action = str(fix_action or "").strip().lower()

    critical_types = {
        "fact_conflict",
        "date_order_error",
        "mixed_field",
        "mixed_exam_into_labs",
        "mixed_lab_into_exams",
        "missing_tail",
        "repetition",
        "format_collapse",
        "daily_log_style",
        "duplicate_content",
        "wrong_diagnosis",
        "wrong_exam_result",
        "wrong_lab_result",
        "structure_error",
        "timeline_error"
    }

    # LABS 缺尾巴是你这里很典型也很高价值的问题
    if field == "LABS" and et == "missing_tail" and fix_action == "append":
        return True

    return et in critical_types


def patch_allowed_in_round(patch: Dict[str, Any], round_idx: int, max_loops: int) -> bool:
    """
    对 Judge 产出的 patch 再做一次程序侧安全过滤。
    防止后期轮次 patch 仍然过于激进。
    """
    return len(inspect_patch_contract(patch, round_idx, max_loops).get("fail_reasons", [])) == 0


def inspect_patch_contract(patch: Dict[str, Any], round_idx: int, max_loops: int) -> Dict[str, Any]:
    """Return the programmatic repair-contract checks for one Judge patch."""

    policy = get_round_policy(round_idx, max_loops)

    fix_action = str(patch.get("fix_action", "")).strip().lower()
    field = str(patch.get("field", "")).strip()
    reason = str(patch.get("reason", "")).strip()
    bad_span = str(patch.get("bad_span", "")).strip()
    suggested_rewrite = str(patch.get("suggested_rewrite", "")).strip()
    append_text = str(patch.get("append_text", "")).strip()
    fail_reasons: List[str] = []

    if fix_action == "append" and not policy["allow_append"]:
        fail_reasons.append("append_not_allowed_in_round")
    if fix_action == "delete" and not policy["allow_delete"]:
        fail_reasons.append("delete_not_allowed_in_round")
    if fix_action == "replace" and not policy["allow_replace"]:
        fail_reasons.append("replace_not_allowed_in_round")
    if fix_action not in {"append", "delete", "replace"}:
        fail_reasons.append("unknown_action")

    # 第2轮开始：append 只允许用于 LABS 的 missing_tail 类场景
    if round_idx >= 1 and fix_action == "append":
        # 这里没有 error_type，所以只能通过 field + 文本特征做保守限制
        # 你这里 append 几乎就是给 LABS missing_tail 用的
        if field != "LABS":
            fail_reasons.append("later_round_append_only_allows_labs")
        if len(append_text) > 300:
            fail_reasons.append("append_too_long")

    # 第3轮以后：replace 必须是短替换，delete 也不能过大
    if round_idx >= 2:
        if fix_action == "replace":
            if len(suggested_rewrite) > 120:
                fail_reasons.append("rewrite_too_long")
            if bad_span and len(bad_span) > 120:
                fail_reasons.append("bad_span_too_long")
        if fix_action == "delete":
            if bad_span and len(bad_span) > 150:
                fail_reasons.append("bad_span_too_long")

    # 避免 reason 空、但 patch 很激进
    if fix_action in {"replace", "delete", "append"} and not reason:
        fail_reasons.append("empty_reason")

    return {
        "field": field,
        "fix_action": fix_action,
        "round_idx": round_idx,
        "round_label": policy.get("label", ""),
        "append_len": len(append_text),
        "rewrite_len": len(suggested_rewrite),
        "bad_span_len": len(bad_span),
        "reason_present": bool(reason),
        "contract_passed": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
    }



def apply_patches_to_summary(current_summary: Dict[str, Any],
                             patches: List[Dict[str, Any]],
                             key_mapping: Dict[str, str],
                             round_idx: int = 0,
                             max_loops: int = 5,
                             contract_checks: Optional[List[Dict[str, Any]]] = None) -> Tuple[Dict[str, Any], int]:
    """
    将 Judge 产出的 patch 应用到 current_summary。
    注意：这里只执行 patch，不生成医学内容。
    """
    changed_fields = 0
    round_policy = get_round_policy(round_idx, max_loops)

    allowed_patches: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for idx, patch in enumerate(patches):
        check = inspect_patch_contract(patch, round_idx, max_loops)
        check["patch_index"] = idx
        if check["contract_passed"]:
            allowed_patches.append((patch, check))
        elif contract_checks is not None:
            check["field_allowed"] = bool(key_mapping.get(check.get("field", "")))
            check["bad_span_matched"] = False
            check["applied"] = False
            contract_checks.append(check)

    # 按轮次再次限制 patch 数
    selected = allowed_patches[:round_policy["max_patches"]]
    if contract_checks is not None:
        selected_ids = {id(patch) for patch, _check in selected}
        for patch, check in allowed_patches[round_policy["max_patches"]:]:
            if id(patch) not in selected_ids:
                check = dict(check)
                check["contract_passed"] = False
                check["fail_reasons"] = list(check.get("fail_reasons", [])) + ["max_patches_exceeded"]
                check["field_allowed"] = bool(key_mapping.get(check.get("field", "")))
                check["bad_span_matched"] = False
                check["applied"] = False
                contract_checks.append(check)

    for patch, check in selected:
        short_k = patch.get("field", "")
        fix_action = patch.get("fix_action", "")
        bad_span = patch.get("bad_span", "")
        suggested_rewrite = patch.get("suggested_rewrite", "")
        append_text = patch.get("append_text", "")

        long_k = key_mapping.get(short_k, "")
        if not long_k or long_k not in current_summary:
            if contract_checks is not None:
                check.update({
                    "field_allowed": False,
                    "bad_span_matched": False,
                    "applied": False,
                    "contract_passed": False,
                    "fail_reasons": list(check.get("fail_reasons", [])) + ["field_not_allowed"],
                })
                contract_checks.append(check)
            continue

        old_val = str(current_summary.get(long_k, "") or "")
        new_val = old_val
        check["field_allowed"] = True
        check["bad_span_matched"] = bool(bad_span and bad_span in old_val)

        if fix_action == "append":
            # 第3轮及以后，不允许 append
            if not round_policy["allow_append"]:
                print(f"  [PatchSkip] 当前轮次不允许 append：字段={long_k}")
                if contract_checks is not None:
                    check.update({
                        "applied": False,
                        "contract_passed": False,
                        "fail_reasons": list(check.get("fail_reasons", [])) + ["append_not_allowed_in_round"],
                    })
                    contract_checks.append(check)
                continue
            new_val = smart_append_text(old_val, append_text)

        elif fix_action == "replace":
            if bad_span and bad_span in old_val:
                new_val = old_val.replace(bad_span, suggested_rewrite, 1)
            else:
                print(
                    f"  [PatchSkip] replace 未执行：字段={long_k}，"
                    f"原因=bad_span 未命中原文，避免整字段替换。"
                )
                if contract_checks is not None:
                    check.update({
                        "applied": False,
                        "contract_passed": False,
                        "fail_reasons": list(check.get("fail_reasons", [])) + ["bad_span_not_found"],
                    })
                    contract_checks.append(check)
                continue

        elif fix_action == "delete":
            if bad_span and bad_span in old_val:
                new_val = old_val.replace(bad_span, "", 1)
                new_val = re.sub(r"\n{3,}", "\n\n", new_val).strip()
            else:
                if contract_checks is not None:
                    check.update({
                        "applied": False,
                        "contract_passed": False,
                        "fail_reasons": list(check.get("fail_reasons", [])) + ["bad_span_not_found"],
                    })
                    contract_checks.append(check)
                continue

        if new_val != old_val:
            current_summary[long_k] = new_val
            changed_fields += 1
            if contract_checks is not None:
                check.update({
                    "applied": True,
                    "old_len": len(old_val),
                    "new_len": len(new_val),
                    "diff_ratio": round(abs(len(new_val) - len(old_val)) / max(len(old_val), 1), 4),
                    "fail_reasons": list(check.get("fail_reasons", [])),
                })
                contract_checks.append(check)
        elif contract_checks is not None:
            check.update({
                "applied": False,
                "old_len": len(old_val),
                "new_len": len(new_val),
                "diff_ratio": 0.0,
                "contract_passed": False,
                "fail_reasons": list(check.get("fail_reasons", [])) + ["no_change"],
            })
            contract_checks.append(check)

    return current_summary, changed_fields


# -----------------------------------------------------------------------------
# File names and fixed schema keys
# -----------------------------------------------------------------------------
# 这些常量把中文字段名集中到一个地方，后面节点逻辑只引用变量，避免到处手写长字段。
DEFAULT_INPUT_FILE = "前五百条数据.json"
DEFAULT_OUTPUT_FILE = "0615_500条数据_预测结果.json"
DEFAULT_TIMING_FILE = "0615_500条数据_时间统计.json"
DEFAULT_VOTE_FILE = "0615_500条数据_投票轮次统计.json"
DEFAULT_TRACE_DIR = "0615_traces"

DEFAULT_MAX_WORKERS = 6
DEFAULT_MAX_LOOPS = 5

FINAL_STATUS_ALL_APPROVED = "all_approved"
FINAL_STATUS_PATCHED_THEN_APPROVED = "patched_then_approved"
FINAL_STATUS_JUDGE_NO_PATCH = "judge_no_patch"
FINAL_STATUS_PATCH_NOT_APPLIED = "patch_not_applied"
FINAL_STATUS_MAX_LOOPS_REACHED = "max_loops_reached"
FINAL_STATUS_ERROR = "error"
FINAL_STATUS_LEGACY_NUMERIC = "legacy_numeric"
FINAL_STATUS_LEGACY_SENTINEL = "legacy_sentinel"

DATA_CONTENT = "数据内容"

SEX = "性别"
AGE = "年龄"
HOSPITAL_NO = "住院号"
PATHOLOGY_NO = "病理号"
ADM_DATE = "入院时间"
DIS_DATE = "出院时间"
ADM_COND = "入院情况（包括主要症状和体征）"
PHYSICAL = "查体"
DIAG_IN = "入院诊断"
LABS = "检验结果（包括入院和出院时主要检验情况及日期）"
EXAMS = "特殊检查（包括X线、心电图、内窥镜、同位素等检查及日期）"
COURSE = "诊疗经过（包括手术情况及日期）"
DIAG_OUT = "出院诊断"
COND_OUT = "出院情况（包括主要症状和体征）"
ADVICE = "出院医嘱"
SIGNATURE = "医师签名"

# 投票和 Judge 使用短字段名，最终 summary 使用中文长字段名；这里负责互相映射。
SHORT_TO_LONG_FIELD = {
    "LABS": LABS,
    "EXAMS": EXAMS,
    "COURSE": COURSE,
    "DIAG_OUT": DIAG_OUT,
    "COND_OUT": COND_OUT,
    "ADM_DATE": ADM_DATE,
    "DIS_DATE": DIS_DATE,
    "DIAG_IN": DIAG_IN,
    "ADM_COND": ADM_COND,
    "PHYSICAL": PHYSICAL,
}
LONG_TO_SHORT_FIELD = {value: key for key, value in SHORT_TO_LONG_FIELD.items()}

# 每个 Agent 只能质控自己负责的字段，避免 Agent 越权修改别的部分。
AGENT_TO_KEYS = {
    "Agent1": [ADM_COND, PHYSICAL, DIAG_OUT, COND_OUT, ADM_DATE, DIS_DATE, DIAG_IN],
    "Agent2": [COURSE],
    "Agent3": [EXAMS],
    "Agent4": [LABS],
}

# 每个 Agent 生成检索词时的角色说明。这里替代旧版内嵌在函数里的大段配置。
AGENT_QUERY_CONFIGS = {
    "Agent1": {
        "role": "核对病人的【基础档案信息】，包括：入院和出院时间、入院情况（格式为以...住院）、入院查体（主要指体温、神志、肌力？级）、以及最终的诊断名称。",
        "examples": "入院情况：以什么住院\n查体：近端肌力I级\n入院诊断：1.",
    },
    "Agent2": {
        "role": "核对病人的【临床诊疗过程】，主要检查诊疗经过的描述是否存在明显错误。输出“诊疗计划”、“诊疗意见”、“治疗上”、“今日处理”等词（不需要输出句子了）",
        "examples": "“诊疗计划”\n“诊疗意见”\n“治疗上”",
    },
    "Agent3": {
        "role": "核对病人的【特殊检查】，包括：所有影像学（CT/B超/磁共振）、心电图、内镜等“器械检查”的结论。严禁搜索生化、血常规等化验单。",
        "examples": "2020-10-15 颈动脉超声或胸部CT报告结论\n2021-5-6 心电图报告结论",
    },
    "Agent4": {
        "role": "核对病人的【检验结果】（化验单），包括：血常规、尿粪常规、生化指标、凝血、免疫等数值，特别是带有上升/下降箭头的异常指标。严禁搜索CT/B超等器械检查。",
        "examples": "2020-10-10 查房时血常规白细胞及淋巴细胞数值\n2020-10-12 粪常规\n2022-5-6 丙型肝炎病毒抗体 <0.02（阴性）",
    },
}


# -----------------------------------------------------------------------------
# Graph cache
# -----------------------------------------------------------------------------
# patient_graph 和 batch_graph compile 后缓存起来，避免每处理一个病人都重建图。
_PATIENT_GRAPH_APP = None
_BATCH_GRAPH_APP = None


@dataclass(frozen=True)
class WorkflowConfig:
    """整个批处理工作流的配置项。"""

    input_file: Path
    output_file: Path
    timing_file: Path
    vote_file: Path
    trace_dir: Path
    max_workers: int = DEFAULT_MAX_WORKERS
    max_loops: int = DEFAULT_MAX_LOOPS
    limit: Optional[int] = None
    patient_ids: Tuple[str, ...] = ()


@dataclass
class PatientRunResult:
    """单个病人的最终执行结果，供 batch_graph 汇总保存。"""

    patient_id: str
    summary: Dict[str, Any]
    cost_time: float
    vote_rounds: int
    final_status: str
    accepted_reject_count: int = 0
    filtered_reject_count: int = 0
    patch_count: int = 0
    applied_patch_count: int = 0

    @property
    def ok(self) -> bool:
        return "error" not in self.summary


class PatientGraphState(TypedDict, total=False):
    """patient_graph 的共享状态。

    LangGraph 节点之间不靠一堆局部变量传参，而是读写这个 state。字段按执行顺序
    大致分为：输入、初始化资源、RAG 三类材料域、Agent 初稿、中间证据、投票循环状态。
    """

    patient_id: str
    patient_record: Dict[str, Any]
    db_conn: Any
    max_loops: int
    ext_id: str
    data_content: List[Dict[str, Any]]
    rag: Any
    llm: Any
    agents: Dict[str, Any]
    judge: Any
    header_src: str
    footer_src: str
    first_course_src: str
    ward_round_list: List[str]
    ward_round_for_agent2: str
    ward_round_src: str
    last_note: str
    text_stream: str
    lab_db_dict: Dict[str, Any]
    exam_src: str
    admin_data: Dict[str, Any]
    course_text: str
    exam_text: str
    lab_text: str
    current_summary: Dict[str, Any]
    agent_tasks: Dict[str, str]
    evidence_dict: Dict[str, str]
    evidence_pkg_dict: Dict[str, Any]
    trace: Dict[str, Any]
    round_idx: int
    passed_agents: set
    current_votes: List[Tuple[str, str]]
    objections: List[Dict[str, Any]]
    objection_evidences: List[Dict[str, str]]
    allowed_fields_to_fix: set
    actual_vote_rounds: int
    final_status: str
    loop_status: str


class BatchGraphState(TypedDict, total=False):
    """batch_graph 的共享状态，负责输入、断点续跑、进度统计和输出文件。"""

    config: WorkflowConfig
    input_data: Dict[str, Any]
    results: Dict[str, Any]
    timing_results: Dict[str, float]
    vote_stats: Dict[str, Any]
    pending_data: Dict[str, Any]
    processed_count: int
    total_pending: int


# -----------------------------------------------------------------------------
# JSON persistence helpers
# -----------------------------------------------------------------------------
# 这一组函数只负责读写文件和统计结构，不包含任何医学/Agent 逻辑。
def read_json_file(path: Path, default: Any) -> Any:
    """读取 JSON 文件；文件不存在时返回默认值，用于断点续跑。"""

    if not path.exists():
        return default
    if path.stat().st_size == 0:
        print(f"[0615][batch] warning: empty JSON file ignored: {path}")
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file: {path}. Delete or fix it before resuming.") from exc


def write_json_file_atomic(path: Path, payload: Any) -> None:
    """原子写 JSON：先写临时文件，再替换正式文件，减少中途崩溃导致文件损坏。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    os.replace(tmp_path, path)


def _trace_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def _trace_elapsed(started_at: float) -> float:
    return round(max(0.0, time.time() - started_at), 3)


def _trace_path_part(value: Any) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value or "").strip())
    cleaned = cleaned.strip(" .")
    return cleaned or "unknown_patient"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return str(value)


def init_patient_trace(patient_id: str, patient_record: Dict[str, Any], max_loops: int) -> Dict[str, Any]:
    data_content = patient_record.get(DATA_CONTENT, [])
    return {
        "schema_version": "0615.trace.v1",
        "patient_id": patient_id,
        "ext_id": patient_record.get("ID", patient_id),
        "started_at": _trace_now(),
        "max_loops": max_loops,
        "input_meta": {
            "record_keys": sorted(str(k) for k in patient_record.keys()),
            "data_content_count": len(data_content) if isinstance(data_content, list) else 0,
        },
        "draft": {},
        "retrieval": {},
        "rounds": [],
        "timing": {},
        "final": {},
    }


def _ensure_trace_round(trace: Dict[str, Any], round_idx: int) -> Dict[str, Any]:
    rounds = trace.setdefault("rounds", [])
    while len(rounds) <= round_idx:
        rounds.append(
            {
                "round": len(rounds) + 1,
                "pending_agents": [],
                "agent_votes": [],
                "accepted_rejects": [],
                "filtered_rejects": [],
                "judge": {},
            }
        )
    return rounds[round_idx]


def _compact_evidence_package(package: Dict[str, Any],
                              max_records: int = 4,
                              max_chunks: int = 3,
                              max_text_chars: int = 900) -> List[Dict[str, Any]]:
    records = []
    for pkg in package.get("packages", [])[:max_records]:
        chunks = []
        for chunk in pkg.get("matched_chunks", [])[:max_chunks]:
            chunks.append(
                {
                    "score": chunk.get("score", 0.0),
                    "chunk_type": chunk.get("chunk_type", ""),
                    "date": chunk.get("anchor_date") or chunk.get("record_time", ""),
                    "text": _truncate_text(str(chunk.get("chunk_text", "") or ""), max_text_chars),
                }
            )
        records.append(
            {
                "source_name": pkg.get("source_name", ""),
                "source_type": pkg.get("source_type", ""),
                "record_time": pkg.get("record_time", ""),
                "title": pkg.get("title", ""),
                "source_record_id": pkg.get("source_record_id", ""),
                "best_score": pkg.get("best_score", 0.0),
                "all_dates": pkg.get("all_dates", []),
                "matched_chunks": chunks,
                "full_text_preview": _truncate_text(str(pkg.get("full_text", "") or ""), max_text_chars),
            }
        )
    return records


def _summary_diff(before: Dict[str, Any], after: Dict[str, Any]) -> List[Dict[str, Any]]:
    diffs = []
    for field in sorted(set(before) | set(after)):
        old_value = before.get(field, "")
        new_value = after.get(field, "")
        if old_value != new_value:
            diffs.append(
                {
                    "field": field,
                    "before": old_value,
                    "after": new_value,
                }
            )
    return diffs


def _summarize_trace_counts(trace: Dict[str, Any]) -> Dict[str, int]:
    """Summarize deliberation counters from the trace rounds."""

    rounds = trace.get("rounds", [])
    if not isinstance(rounds, list):
        rounds = []

    accepted_reject_count = 0
    filtered_reject_count = 0
    patch_count = 0
    applied_patch_count = 0
    rounds_executed = 0

    for round_item in rounds:
        if not isinstance(round_item, dict):
            continue
        has_activity = bool(round_item.get("agent_votes")) or bool(round_item.get("judge"))
        if has_activity:
            rounds_executed += 1
        accepted = round_item.get("accepted_rejects", [])
        filtered = round_item.get("filtered_rejects", [])
        if isinstance(accepted, list):
            accepted_reject_count += len(accepted)
        if isinstance(filtered, list):
            filtered_reject_count += len(filtered)
        judge = round_item.get("judge", {})
        if isinstance(judge, dict):
            try:
                patch_count += int(judge.get("patch_count") or 0)
            except (TypeError, ValueError):
                pass
            try:
                applied_patch_count += int(judge.get("applied_count") or 0)
            except (TypeError, ValueError):
                pass

    return {
        "rounds_executed": rounds_executed,
        "accepted_reject_count": accepted_reject_count,
        "filtered_reject_count": filtered_reject_count,
        "patch_count": patch_count,
        "applied_patch_count": applied_patch_count,
    }


def _trace_has_applied_patch(trace: Dict[str, Any]) -> bool:
    return _summarize_trace_counts(trace)["applied_patch_count"] > 0


def write_patient_trace(trace_dir: Path, patient_id: str, trace: Dict[str, Any]) -> Path:
    trace = _json_safe(trace)
    if isinstance(trace, dict):
        trace["saved_at"] = _trace_now()
    trace_path = trace_dir / _trace_path_part(patient_id) / "trace.json"
    write_json_file_atomic(trace_path, trace)
    return trace_path


def empty_vote_stats() -> Dict[str, Any]:
    """创建结构化投票/终止状态统计的空结构。"""

    return {"summary_by_status": {}, "summary_by_rounds": {}, "details": {}}


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_vote_detail(raw_detail: Any) -> Dict[str, Any]:
    """Normalize both new structured details and legacy numeric round counts."""

    if isinstance(raw_detail, dict):
        rounds = raw_detail.get("rounds_executed", raw_detail.get("vote_rounds"))
        try:
            rounds_executed = int(rounds) if rounds is not None else None
        except (TypeError, ValueError):
            rounds_executed = None
        final_status = str(raw_detail.get("final_status") or "unknown")
        return {
            "rounds_executed": rounds_executed,
            "final_status": final_status,
            "accepted_reject_count": _coerce_int(raw_detail.get("accepted_reject_count")),
            "filtered_reject_count": _coerce_int(raw_detail.get("filtered_reject_count")),
            "patch_count": _coerce_int(raw_detail.get("patch_count")),
            "applied_patch_count": _coerce_int(raw_detail.get("applied_patch_count")),
        }

    try:
        legacy_rounds = int(raw_detail)
    except (TypeError, ValueError):
        legacy_rounds = None
    if legacy_rounds is not None and legacy_rounds > DEFAULT_MAX_LOOPS:
        return {
            "rounds_executed": None,
            "final_status": FINAL_STATUS_LEGACY_SENTINEL,
            "accepted_reject_count": 0,
            "filtered_reject_count": 0,
            "patch_count": 0,
            "applied_patch_count": 0,
        }
    return {
        "rounds_executed": legacy_rounds,
        "final_status": FINAL_STATUS_LEGACY_NUMERIC,
        "accepted_reject_count": 0,
        "filtered_reject_count": 0,
        "patch_count": 0,
        "applied_patch_count": 0,
    }


def recompute_vote_summary(vote_stats: Dict[str, Any]) -> None:
    """根据每个病人的结构化 details，重新汇总状态和真实轮次。"""

    vote_stats["summary_by_status"] = {}
    vote_stats["summary_by_rounds"] = {}
    details = vote_stats.get("details", {})
    if not isinstance(details, dict):
        vote_stats["details"] = {}
        return
    normalized_details = {}
    for patient_id, raw_detail in details.items():
        detail = _normalize_vote_detail(raw_detail)
        normalized_details[str(patient_id)] = detail
        status_key = str(detail.get("final_status") or "unknown")
        vote_stats["summary_by_status"][status_key] = vote_stats["summary_by_status"].get(status_key, 0) + 1
        rounds_executed = detail.get("rounds_executed")
        if rounds_executed is not None:
            rounds_key = str(rounds_executed)
            vote_stats["summary_by_rounds"][rounds_key] = vote_stats["summary_by_rounds"].get(rounds_key, 0) + 1
    vote_stats["details"] = normalized_details


def normalize_vote_stats(raw_vote_data: Any) -> Dict[str, Any]:
    """兼容旧统计文件，只保留 details 后重新计算结构化 summary。"""

    stats = empty_vote_stats()
    if isinstance(raw_vote_data, dict) and isinstance(raw_vote_data.get("details"), dict):
        stats["details"] = raw_vote_data["details"]
    recompute_vote_summary(stats)
    return stats


def persist_progress(state: BatchGraphState) -> None:
    """每完成一个病人就保存结果、耗时和投票统计，支持中断后继续跑。"""

    config = state["config"]
    write_json_file_atomic(config.output_file, state.get("results", {}))

    timing_results = state.get("timing_results", {})
    if timing_results:
        avg_cost = sum(timing_results.values()) / len(timing_results)
        write_json_file_atomic(
            config.timing_file,
            {
                "average_cost_time_seconds": round(avg_cost, 2),
                "total_recorded": len(timing_results),
                "details": timing_results,
            },
        )

    vote_stats = state.get("vote_stats", empty_vote_stats())
    recompute_vote_summary(vote_stats)
    write_json_file_atomic(config.vote_file, vote_stats)


# -----------------------------------------------------------------------------
# Patient-level helper functions
# -----------------------------------------------------------------------------
# 这一组函数服务 patient_graph：清洗 LLM JSON、构造 Agent 任务、生成检索词、
# 以及把 Agent 名称路由到旧版对应的 vote 方法。
def _clean_json_from_llm(text: str) -> Dict[str, Any]:
    """从 LLM 输出里提取 JSON 对象，兼容 ```json 包裹和前后解释文字。"""

    if not text:
        return {}
    cleaned = text.replace("```json", "").replace("```", "").strip()
    match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
    if not match:
        return {}
    try:
        # 这里解析 Agent1 的基础信息 JSON；解析失败时返回空 dict，
        # 后续 summary 会用默认值继续跑，避免单条记录直接中断。
        parsed = json.loads(match.group(1))
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _format_names(data: Dict[str, Any], role_key: str) -> str:
    """把医生姓名列表整理成去重后的签名字符串。"""

    names = data.get(role_key, [])
    if isinstance(names, list):
        return " ".join(sorted({str(name) for name in names if str(name).strip()}))
    return str(names) if names else ""


def _build_agent_tasks(summary: Dict[str, Any]) -> Dict[str, str]:
    """从当前 summary 中拆出每个 Agent 本轮需要核查的片段。"""

    return {
        "Agent1": (
            f"入院时间：{summary.get(ADM_DATE)}\n"
            f"出院：{summary.get(DIS_DATE)}\n"
            f"入院情况：{summary.get(ADM_COND)}\n"
            f"查体：{summary.get(PHYSICAL, '')}\n"
            f"诊断：{summary.get(DIAG_OUT)}"
        ),
        "Agent2": f"诊疗经过：{summary.get(COURSE)}",
        "Agent3": f"特殊检查：{summary.get(EXAMS)}",
        "Agent4": f"检验结果：{summary.get(LABS)}",
    }


def _make_search_queries(llm: Any, agent_name: str, content_snippet: str) -> List[str]:
    """让 LLM 为某个 Agent 生成检索词，用于后续向量检索证据。"""

    config = AGENT_QUERY_CONFIGS.get(agent_name, AGENT_QUERY_CONFIGS["Agent1"])
    prompt = f"""
你需要为【{agent_name}】生成用于检索病历证据的关键词。

角色范围：
{config["role"]}

待核查内容：
{content_snippet}

请输出 3 条最有价值的检索语句，每行一条，不要输出 JSON。
示例：
{config["examples"]}
"""
    queries_text = llm.generate(prompt)
    search_queries: List[str] = []
    for raw_line in str(queries_text).splitlines():
        query = re.sub(r"^[\d\.\-\*]+\s*", "", raw_line.strip()).strip()
        if query:
            search_queries.append(query)
    return search_queries[:5]


def _agent_vote(state: PatientGraphState, agent_name: str) -> Tuple[str, str]:
    """根据 Agent 名称调用对应 vote 方法。

    Agent4 额外需要 tail_hint，用来提示检验结果是否漏掉了后续日期。
    """

    agents = state["agents"]
    llm = state["llm"]
    summary = state["current_summary"]
    evidence = state["evidence_dict"].get(agent_name, "")
    round_idx = state["round_idx"]
    max_loops = state["max_loops"]

    if agent_name == "Agent1":
        return agents["Agent1"].vote(llm, summary, evidence, round_idx=round_idx, max_loops=max_loops)
    if agent_name == "Agent2":
        return agents["Agent2"].vote(llm, summary, evidence, round_idx=round_idx, max_loops=max_loops)
    if agent_name == "Agent3":
        return agents["Agent3"].vote(llm, summary, evidence, round_idx=round_idx, max_loops=max_loops)
    if agent_name == "Agent4":
        tail_hint = build_agent4_tail_hint(summary, state["evidence_pkg_dict"].get(agent_name, {}))
        return agents["Agent4"].vote(
            llm,
            summary,
            evidence,
            tail_hint,
            round_idx=round_idx,
            max_loops=max_loops,
        )
    raise ValueError(f"Unknown agent: {agent_name}")


# -----------------------------------------------------------------------------
# Patient graph nodes
# -----------------------------------------------------------------------------
# 每个函数都是一个 LangGraph 节点，输入/输出都通过 PatientGraphState 传递。
def patient_prepare_node(state: PatientGraphState) -> PatientGraphState:
    """patient_graph 第一步：准备 RAG 材料域、LLM、Agent 实例和原始材料。

    这一节点对应旧版 process_single_patient 前半段：取出病人数据、初始化
    ScopeRAGEngine，并拆分出档案域、病程域、检查检验域。
    """

    node_started = time.time()
    patient_id = state["patient_id"]
    patient_record = state["patient_record"]
    trace = state.get("trace", {})
    data_content = patient_record.get(DATA_CONTENT, [])
    if not data_content:
        raise ValueError("缺少数据内容")

    rag = ScopeRAGEngine(data_content)
    llm = RealSmallLLM(patient_id=patient_id)
    header_src, footer_src = rag.retrieve_archive_scope()
    first_course_src, ward_round_list, last_note = rag.retrieve_course_scope()
    ward_round_for_agent2 = "\n".join(ward_round_list[:-1] if ward_round_list and last_note in ward_round_list[-1] else ward_round_list)
    ward_round_src = "\n".join(ward_round_list)
    text_stream, lab_db_dict, exam_src = rag.retrieve_exam_lab_scope()
    trace["scope"] = {
        "header_preview": _truncate_text(header_src, 900),
        "footer_preview": _truncate_text(footer_src, 900),
        "first_course_preview": _truncate_text(first_course_src, 900),
        "ward_round_count": len(ward_round_list),
        "last_note_preview": _truncate_text(last_note, 900),
        "text_stream_chars": len(text_stream or ""),
        "lab_item_count": len(lab_db_dict) if isinstance(lab_db_dict, dict) else 0,
        "exam_preview": _truncate_text(exam_src, 900),
    }
    trace.setdefault("timing", {})["prepare_seconds"] = _trace_elapsed(node_started)

    return {
        "ext_id": patient_record.get("ID", patient_id),
        "data_content": data_content,
        "rag": rag,
        "llm": llm,
        "agents": {
            "Agent1": Agent1_Admin(),
            "Agent2": Agent2_CourseWriter(),
            "Agent3": Agent3_ExamExtractor(),
            "Agent4": Agent4_DataClerk(),
        },
        "judge": Agent5_Judge(llm),
        "header_src": header_src,
        "footer_src": footer_src,
        "first_course_src": first_course_src,
        "ward_round_list": ward_round_list,
        "ward_round_for_agent2": ward_round_for_agent2,
        "ward_round_src": ward_round_src,
        "last_note": last_note,
        "text_stream": text_stream,
        "lab_db_dict": lab_db_dict,
        "exam_src": exam_src,
        "actual_vote_rounds": 0,
        "final_status": "",
        "trace": trace,
    }


def patient_generate_draft_node(state: PatientGraphState) -> PatientGraphState:
    """并行运行 Agent1-4，生成出院小结初稿所需的四类内容。

    Agent1 和 Agent2 先并行启动；Agent3/4 需要 Agent1 提取出的入出院时间等
    结构化信息，所以等 Agent1 完成后再启动，但仍可与 Agent2 并行。
    """

    node_started = time.time()
    trace = state.get("trace", {})
    trace.setdefault("draft", {})
    agents = state["agents"]
    llm = state["llm"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        future_admin = executor.submit(
            agents["Agent1"].run,
            llm,
            state["header_src"],
            state["footer_src"],
            state["last_note"],
            state["ext_id"],
        )
        future_course = executor.submit(
            agents["Agent2"].run,
            llm,
            state["first_course_src"],
            state["ward_round_for_agent2"],
            state["last_note"],
        )

        admin_data = _clean_json_from_llm(future_admin.result())
        future_exam = executor.submit(
            agents["Agent3"].run,
            llm,
            state["ward_round_src"],
            state["exam_src"],
            admin_data,
        )
        future_lab = executor.submit(
            agents["Agent4"].run,
            llm,
            state["text_stream"],
            state["lab_db_dict"],
            admin_data,
        )

        course_text = future_course.result()
        exam_text = future_exam.result()
        lab_text = future_lab.result()

    trace["draft"]["agent_outputs"] = {
        "Agent1_admin_json": admin_data,
        "Agent2_course_preview": _truncate_text(course_text, 1600),
        "Agent3_exam_preview": _truncate_text(exam_text, 1600),
        "Agent4_lab_preview": _truncate_text(lab_text, 1600),
    }
    trace.setdefault("timing", {})["generate_draft_seconds"] = _trace_elapsed(node_started)

    return {
        "admin_data": admin_data,
        "course_text": course_text,
        "exam_text": exam_text,
        "lab_text": lab_text,
        "trace": trace,
    }


def patient_build_summary_node(state: PatientGraphState) -> PatientGraphState:
    """把各 Agent 输出组装成统一的出院小结 summary。"""

    node_started = time.time()
    trace = state.get("trace", {})
    trace.setdefault("draft", {})
    data = state["admin_data"]
    directors = _format_names(data, "主任医师列表")
    attendings = _format_names(data, "主治医师列表")
    residents = _format_names(data, "住院医师列表")
    interns = _format_names(data, "实习医师列表")
    signature_block = (
        f"医师签名：副主任/主任医师：{directors} "
        f"主治医师：{attendings} "
        f"住院医师：{residents} "
        f"实习医师：{interns}\n"
        "其他：本单一式两份，一份医院，一份交患者或代理人"
    )
    suggestion_block = "建议您 门诊随访"

    summary = {
        SEX: data.get(SEX, ""),
        AGE: data.get(AGE, ""),
        HOSPITAL_NO: data.get(HOSPITAL_NO, state["ext_id"]),
        PATHOLOGY_NO: "/",
        ADM_DATE: data.get(ADM_DATE, ""),
        DIS_DATE: data.get(DIS_DATE, ""),
        ADM_COND: data.get("入院情况", ""),
        PHYSICAL: data.get(PHYSICAL, ""),
        DIAG_IN: data.get(DIAG_IN, ""),
        LABS: state["lab_text"],
        EXAMS: state["exam_text"],
        COURSE: str(state["course_text"]) + "病理诊断：\n",
        DIAG_OUT: data.get(DIAG_OUT, ""),
        COND_OUT: data.get("出院情况", ""),
        ADVICE: f"{data.get(ADVICE, '')}\n{suggestion_block}",
        SIGNATURE: signature_block,
    }
    trace["draft"]["initial_summary"] = summary.copy()
    trace.setdefault("timing", {})["build_summary_seconds"] = _trace_elapsed(node_started)

    return {
        "current_summary": summary.copy(),
        "agent_tasks": _build_agent_tasks(summary),
        "round_idx": 0,
        "passed_agents": set(),
        "loop_status": "vote",
        "trace": trace,
    }


def patient_retrieve_evidence_node(state: PatientGraphState) -> PatientGraphState:
    """为每个 Agent 独立生成检索词，并检索对应证据包。

    证据只生成一次，后续多轮投票复用，避免每一轮都重新做向量检索。
    """

    node_started = time.time()
    trace = state.get("trace", {})
    vdb = VectorDatabase(state["db_conn"], state["patient_id"])
    evidence_dict: Dict[str, str] = {}
    evidence_pkg_dict: Dict[str, Any] = {}
    retrieval_trace: Dict[str, Any] = {}

    def generate_and_search(agent_name: str, content_snippet: str) -> Tuple[str, List[str], Dict[str, Any], Dict[str, Any]]:
        """单个 Agent 的检索子任务：生成 query、向量检索、格式化证据包。"""

        task_started = time.time()
        queries = _make_search_queries(state["llm"], agent_name, content_snippet)
        raw_hits: List[Dict[str, Any]] = []
        query_trace = []
        for query in queries:
            query_started = time.time()
            hits = vdb.search(query, top_k=4)
            raw_hits.extend(hits)
            query_trace.append(
                {
                    "query": query,
                    "hit_count": len(hits),
                    "elapsed_seconds": _trace_elapsed(query_started),
                }
            )
        package = format_evidence_package(agent_name, queries, raw_hits)
        trace_payload = {
            "content_snippet_preview": _truncate_text(content_snippet, 1200),
            "queries": queries,
            "query_trace": query_trace,
            "top_evidence": _compact_evidence_package(package),
            "latest_evidence_date": package.get("latest_evidence_date", ""),
            "elapsed_seconds": _trace_elapsed(task_started),
        }
        return agent_name, queries, package, trace_payload

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(generate_and_search, name, snippet)
            for name, snippet in state["agent_tasks"].items()
        ]
        for future in concurrent.futures.as_completed(futures):
            agent_name, _queries, package, trace_payload = future.result()
            evidence_dict[agent_name] = package.get("formatted_text", "")
            evidence_pkg_dict[agent_name] = package
            retrieval_trace[agent_name] = trace_payload

    trace["retrieval"] = retrieval_trace
    trace.setdefault("timing", {})["retrieve_evidence_seconds"] = _trace_elapsed(node_started)

    return {
        "evidence_dict": evidence_dict,
        "evidence_pkg_dict": evidence_pkg_dict,
        "trace": trace,
    }


def patient_vote_node(state: PatientGraphState) -> PatientGraphState:
    """执行一轮多 Agent 投票。

    已经通过的 Agent 会跳过，只让仍未通过的 Agent 继续检查当前 summary。
    """

    node_started = time.time()
    trace = state.get("trace", {})
    round_trace = _ensure_trace_round(trace, state["round_idx"])
    pending_agents = [name for name in state["agent_tasks"] if name not in state["passed_agents"]]
    round_trace["pending_agents"] = pending_agents
    if not pending_agents:
        final_status = (
            FINAL_STATUS_PATCHED_THEN_APPROVED
            if _trace_has_applied_patch(trace)
            else FINAL_STATUS_ALL_APPROVED
        )
        return {
            "current_votes": [],
            "loop_status": "finish",
            "actual_vote_rounds": state["round_idx"],
            "final_status": final_status,
            "trace": trace,
        }

    print(f"[{state['patient_id']}] LangGraph vote round {state['round_idx'] + 1}: {pending_agents}")
    current_votes: List[Tuple[str, str]] = []

    def vote_one(agent_name: str) -> Tuple[str, str, float]:
        vote_started = time.time()
        vote_text, returned_agent_name = _agent_vote(state, agent_name)
        return vote_text, returned_agent_name, _trace_elapsed(vote_started)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        future_to_agent = {executor.submit(vote_one, name): name for name in pending_agents}
        for future in concurrent.futures.as_completed(future_to_agent):
            name = future_to_agent[future]
            try:
                # 某个 Agent 投票成功，就把它的原始 LLM 输出和 Agent 名称收集起来。
                vote_text, agent_name, elapsed_seconds = future.result()
                current_votes.append((vote_text, agent_name))
                round_trace["agent_votes"].append(
                    {
                        "agent": agent_name,
                        "elapsed_seconds": elapsed_seconds,
                        "raw": vote_text,
                        "json": safe_parse_vote_json(vote_text),
                    }
                )
            except Exception as exc:
                # 单个 Agent 投票失败不让整个病人流程崩掉；本轮会继续处理其他 Agent。
                print(f"  [VoteError] {name}: {exc}")
                round_trace["agent_votes"].append(
                    {
                        "agent": name,
                        "error": str(exc),
                    }
                )

    round_trace["vote_elapsed_seconds"] = _trace_elapsed(node_started)
    return {"current_votes": current_votes, "loop_status": "evaluate", "trace": trace}


def patient_evaluate_votes_node(state: PatientGraphState) -> PatientGraphState:
    """解析投票结果，筛选真正允许进入 Judge 的反对意见。

    这里是安全阀：不仅看 Agent 是否 reject，还会校验字段范围、fix_action、
    证据要求、轮次策略，避免 LLM 乱改不该改的字段。
    """

    node_started = time.time()
    trace = state.get("trace", {})
    round_trace = _ensure_trace_round(trace, state["round_idx"])
    round_trace["accepted_rejects"] = []
    round_trace["filtered_rejects"] = []

    objections: List[Dict[str, Any]] = []
    objection_evidences: List[Dict[str, str]] = []
    allowed_fields_to_fix = set()
    passed_agents = set(state["passed_agents"])
    round_policy = get_round_policy(state["round_idx"], state["max_loops"])
    all_valid_fields = set(SHORT_TO_LONG_FIELD)

    for vote_text, agent_name in state["current_votes"]:
        vote_obj = safe_parse_vote_json(vote_text)
        decision = vote_obj.get("decision", "approve")
        field = vote_obj.get("field", "")
        error_type = vote_obj.get("error_type", "")
        bad_span = vote_obj.get("bad_span", "")
        evidence_quote = vote_obj.get("evidence_quote", "")
        fix_action = vote_obj.get("fix_action", "keep")
        suggested_rewrite = vote_obj.get("suggested_rewrite", "")
        append_text = vote_obj.get("append_text", "")
        reason = vote_obj.get("reason", "")

        if fix_action not in {"keep", "delete", "replace", "append"}:
            fix_action = "keep"

        field_is_valid = bool(field) and field in all_valid_fields
        field_long = SHORT_TO_LONG_FIELD.get(field, "")
        field_in_scope = bool(field_long) and field_long in set(AGENT_TO_KEYS.get(agent_name, []))
        is_reject = decision == "reject"
        filter_reasons: List[str] = []

        if fix_action == "append":
            has_minimum_info = field_is_valid and bool(append_text) and (
                bool(evidence_quote) or str(error_type).strip().lower() == "missing_tail"
            )
        elif fix_action == "replace":
            has_minimum_info = field_is_valid and bool(bad_span) and bool(suggested_rewrite)
        elif fix_action == "delete":
            has_minimum_info = field_is_valid and bool(bad_span)
        else:
            has_minimum_info = False

        if is_reject:
            if not field_is_valid:
                filter_reasons.append("invalid_field")
            if not field_in_scope:
                filter_reasons.append("field_out_of_agent_scope")
            if not has_minimum_info:
                filter_reasons.append("missing_required_patch_info")

        authorized = is_reject and has_minimum_info and field_in_scope
        error_type_norm = str(error_type or "").strip().lower()
        has_evidence = bool(str(evidence_quote or "").strip())

        if authorized:
            if fix_action == "replace" and round_policy["require_evidence_for_replace"]:
                authorized = has_evidence or is_self_evident_error(error_type_norm)
                if not authorized:
                    filter_reasons.append("replace_requires_evidence")
            if authorized and fix_action == "append" and round_policy["require_evidence_for_append"]:
                authorized = has_evidence
                if not authorized:
                    filter_reasons.append("append_requires_evidence")
            if authorized and round_policy["critical_only"]:
                authorized = is_critical_error(error_type_norm, field, fix_action)
                if not authorized:
                    filter_reasons.append("round_policy_critical_only")
            if authorized and fix_action == "append" and not round_policy["allow_append"]:
                authorized = False
                filter_reasons.append("append_not_allowed_in_round")
            if authorized and round_policy["label"] in {"round2", "round3", "round4", "round5"}:
                if fix_action == "append" and not (field == "LABS" and error_type_norm == "missing_tail"):
                    authorized = False
                    filter_reasons.append("later_round_append_only_allows_labs_missing_tail")

        vote_trace = {
            "agent": agent_name,
            "vote_json": vote_obj,
            "authorized": authorized,
            "filter_reasons": filter_reasons,
        }

        if authorized:
            objections.append(
                {
                    "agent": agent_name,
                    "field": field,
                    "error_type": error_type,
                    "bad_span": bad_span,
                    "evidence_quote": evidence_quote,
                    "fix_action": fix_action,
                    "suggested_rewrite": suggested_rewrite,
                    "append_text": append_text,
                    "reason": reason,
                }
            )
            objection_evidences.append(
                {
                    "agent": agent_name,
                    "field": field,
                    "retrieved_evidence": state["evidence_dict"].get(agent_name, ""),
                }
            )
            allowed_fields_to_fix.add(field_long)
            round_trace["accepted_rejects"].append(vote_trace)
            print(f"  -> {agent_name} reject | field={field} | action={fix_action} | type={error_type}")
        else:
            if is_reject:
                round_trace["filtered_rejects"].append(vote_trace)
            passed_agents.add(agent_name)

    if not objections:
        final_status = (
            FINAL_STATUS_PATCHED_THEN_APPROVED
            if _trace_has_applied_patch(trace)
            else FINAL_STATUS_ALL_APPROVED
        )
        round_trace["evaluation_elapsed_seconds"] = _trace_elapsed(node_started)
        return {
            "passed_agents": passed_agents,
            "objections": [],
            "objection_evidences": [],
            "allowed_fields_to_fix": set(),
            "loop_status": "finish",
            "actual_vote_rounds": state["round_idx"] + 1,
            "final_status": final_status,
            "trace": trace,
        }

    round_trace["evaluation_elapsed_seconds"] = _trace_elapsed(node_started)
    return {
        "passed_agents": passed_agents,
        "objections": objections,
        "objection_evidences": objection_evidences,
        "allowed_fields_to_fix": allowed_fields_to_fix,
        "loop_status": "judge",
        "trace": trace,
    }


def patient_judge_node(state: PatientGraphState) -> PatientGraphState:
    """把合格 objections 交给 Judge 生成 patch，并应用到当前 summary。"""

    node_started = time.time()
    trace = state.get("trace", {})
    round_trace = _ensure_trace_round(trace, state["round_idx"])
    before_summary = dict(state["current_summary"])
    judge_evidence_text = "\n\n".join(
        (
            f"[Agent: {item['agent']} | field: {item['field']}]\n"
            f"{item['retrieved_evidence']}"
        )
        for item in state["objection_evidences"]
    )
    judge_input_boundary = {
        "allowed_fields": sorted(str(field) for field in state["allowed_fields_to_fix"]),
        "allowed_short_fields": sorted(
            LONG_TO_SHORT_FIELD.get(field, "")
            for field in state["allowed_fields_to_fix"]
            if field in LONG_TO_SHORT_FIELD
        ),
        "objection_count": len(state["objections"]),
        "objection_evidence_count": len(state["objection_evidences"]),
        "judge_evidence_chars": len(judge_evidence_text),
        "target_field_count": len(state["allowed_fields_to_fix"]),
    }

    judge_patches, patch_count = state["judge"].refine(
        draft_summary=state["current_summary"],
        comments=state["objections"],
        evidence=judge_evidence_text,
        allowed_fields=state["allowed_fields_to_fix"],
        key_mapping=SHORT_TO_LONG_FIELD,
        reverse_mapping=LONG_TO_SHORT_FIELD,
        round_idx=state["round_idx"],
        max_loops=state["max_loops"],
    )
    print(f"  -> Judge patches: {patch_count}")
    if patch_count == 0:
        round_trace["judge"] = {
            "patch_count": patch_count,
            "patches": judge_patches,
            "applied_count": 0,
            "before_summary": before_summary,
            "after_summary": before_summary,
            "diff": [],
            "elapsed_seconds": _trace_elapsed(node_started),
            "input_boundary": judge_input_boundary,
            "patch_contract_checks": [],
        }
        return {
            "loop_status": "finish",
            "actual_vote_rounds": state["round_idx"] + 1,
            "final_status": FINAL_STATUS_JUDGE_NO_PATCH,
            "trace": trace,
        }

    patch_contract_checks: List[Dict[str, Any]] = []
    current_summary, applied_count = apply_patches_to_summary(
        current_summary=state["current_summary"],
        patches=judge_patches,
        key_mapping=SHORT_TO_LONG_FIELD,
        round_idx=state["round_idx"],
        max_loops=state["max_loops"],
        contract_checks=patch_contract_checks,
    )
    print(f"  -> Applied patches: {applied_count}")
    after_summary = dict(current_summary)
    round_trace["judge"] = {
        "patch_count": patch_count,
        "patches": judge_patches,
        "applied_count": applied_count,
        "before_summary": before_summary,
        "after_summary": after_summary,
        "diff": _summary_diff(before_summary, after_summary),
        "elapsed_seconds": _trace_elapsed(node_started),
        "input_boundary": judge_input_boundary,
        "patch_contract_checks": patch_contract_checks,
    }
    if applied_count == 0:
        return {
            "current_summary": current_summary,
            "loop_status": "finish",
            "actual_vote_rounds": state["round_idx"] + 1,
            "final_status": FINAL_STATUS_PATCH_NOT_APPLIED,
            "trace": trace,
        }

    next_round = state["round_idx"] + 1
    if next_round >= state["max_loops"]:
        return {
            "current_summary": current_summary,
            "round_idx": next_round,
            "loop_status": "finish",
            "actual_vote_rounds": next_round,
            "final_status": FINAL_STATUS_MAX_LOOPS_REACHED,
            "trace": trace,
        }

    return {
        "current_summary": current_summary,
        "agent_tasks": _build_agent_tasks(current_summary),
        "round_idx": next_round,
        "loop_status": "vote",
        "trace": trace,
    }


def route_after_vote(state: PatientGraphState) -> str:
    """vote 节点后的条件边：没有待投票 Agent 时结束，否则进入结果解析。"""

    return "finish" if state.get("loop_status") == "finish" else "evaluate"


def route_after_evaluate(state: PatientGraphState) -> str:
    """evaluate 节点后的条件边：没有 objections 就结束，有 objections 就进入 Judge。"""

    return "finish" if state.get("loop_status") == "finish" else "judge"


def route_after_judge(state: PatientGraphState) -> str:
    """Judge 后的条件边：patch 成功且未到上限则回到投票，否则结束。"""

    return "vote" if state.get("loop_status") == "vote" else "finish"


def build_patient_graph():
    """构建单病人 LangGraph：初稿生成 -> 证据检索 -> 多轮质控修订。"""

    graph = StateGraph(PatientGraphState)
    graph.add_node("prepare", patient_prepare_node)
    graph.add_node("generate_draft", patient_generate_draft_node)
    graph.add_node("build_summary", patient_build_summary_node)
    graph.add_node("retrieve_evidence", patient_retrieve_evidence_node)
    graph.add_node("vote_agents", patient_vote_node)
    graph.add_node("evaluate_votes", patient_evaluate_votes_node)
    graph.add_node("judge_refine", patient_judge_node)

    graph.set_entry_point("prepare")
    graph.add_edge("prepare", "generate_draft")
    graph.add_edge("generate_draft", "build_summary")
    graph.add_edge("build_summary", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "vote_agents")
    graph.add_conditional_edges(
        "vote_agents",
        route_after_vote,
        {"evaluate": "evaluate_votes", "finish": END},
    )
    graph.add_conditional_edges(
        "evaluate_votes",
        route_after_evaluate,
        {"judge": "judge_refine", "finish": END},
    )
    graph.add_conditional_edges(
        "judge_refine",
        route_after_judge,
        {"vote": "vote_agents", "finish": END},
    )
    return graph.compile()


def get_patient_graph_app():
    """缓存 patient_graph，避免每处理一个病人都重新 compile。"""

    global _PATIENT_GRAPH_APP
    if _PATIENT_GRAPH_APP is None:
        _PATIENT_GRAPH_APP = build_patient_graph()
    return _PATIENT_GRAPH_APP


# -----------------------------------------------------------------------------
# One-patient runner used by the batch graph
# -----------------------------------------------------------------------------
def process_single_patient_0604(
    patient_id: str,
    patient_record: Dict[str, Any],
    max_loops: int,
    trace_dir: Path,
) -> PatientRunResult:
    """运行一个病人的完整 patient_graph，并包装成可保存的结果对象。"""

    if pymysql is None:
        raise RuntimeError("缺少 pymysql 包，请先运行 pip install -r requirements_0521.txt")

    db_conn = pymysql.connect(**DB_CONFIG)
    started_at = time.time()
    trace = init_patient_trace(patient_id, patient_record, max_loops)

    try:
        # 这里是真正执行单病人 LangGraph 的地方；final_state 里带着最终 summary
        # 和实际投票轮次。
        final_state = get_patient_graph_app().invoke(
            {
                "patient_id": patient_id,
                "patient_record": patient_record,
                "db_conn": db_conn,
                "max_loops": max_loops,
                "trace": trace,
            }
        )
        summary = final_state.get("current_summary", {})
        trace = final_state.get("trace", trace)
        trace_counts = _summarize_trace_counts(trace)
        vote_rounds = int(final_state.get("actual_vote_rounds") or trace_counts["rounds_executed"])
        final_status = str(final_state.get("final_status") or "")
        if not final_status:
            final_status = (
                FINAL_STATUS_PATCHED_THEN_APPROVED
                if trace_counts["applied_patch_count"] > 0
                else FINAL_STATUS_ALL_APPROVED
            )
        cost_time = TIME_TRACKER.get_effective_time(patient_id)
        if cost_time <= 0:
            cost_time = time.time() - started_at
        trace.setdefault("timing", {})["total_wall_seconds"] = round(time.time() - started_at, 2)
        trace.setdefault("timing", {})["effective_seconds"] = round(cost_time, 2)
        trace["final"] = {
            "ok": True,
            "vote_rounds": vote_rounds,
            "rounds_executed": vote_rounds,
            "final_status": final_status,
            "accepted_reject_count": trace_counts["accepted_reject_count"],
            "filtered_reject_count": trace_counts["filtered_reject_count"],
            "patch_count": trace_counts["patch_count"],
            "applied_patch_count": trace_counts["applied_patch_count"],
            "summary": summary,
            "diff_from_initial": _summary_diff(trace.get("draft", {}).get("initial_summary", {}), summary),
        }
        try:
            trace_path = write_patient_trace(trace_dir, patient_id, trace)
            print(f"[0615][trace] patient={patient_id} path={trace_path}")
        except Exception as trace_exc:
            print(f"[0615][trace][warning] patient={patient_id} trace write failed: {trace_exc}")
        return PatientRunResult(
            patient_id=patient_id,
            summary=summary,
            cost_time=round(cost_time, 2),
            vote_rounds=vote_rounds,
            final_status=final_status,
            accepted_reject_count=trace_counts["accepted_reject_count"],
            filtered_reject_count=trace_counts["filtered_reject_count"],
            patch_count=trace_counts["patch_count"],
            applied_patch_count=trace_counts["applied_patch_count"],
        )
    except Exception as exc:
        # 单个病人失败时，返回 {"error": "..."}，让批处理继续跑其他病人。
        cost_time = TIME_TRACKER.get_effective_time(patient_id)
        if cost_time <= 0:
            cost_time = time.time() - started_at
        trace_counts = _summarize_trace_counts(trace)
        vote_rounds = trace_counts["rounds_executed"]
        trace.setdefault("timing", {})["total_wall_seconds"] = round(time.time() - started_at, 2)
        trace.setdefault("timing", {})["effective_seconds"] = round(cost_time, 2)
        trace["final"] = {
            "ok": False,
            "rounds_executed": vote_rounds,
            "final_status": FINAL_STATUS_ERROR,
            "accepted_reject_count": trace_counts["accepted_reject_count"],
            "filtered_reject_count": trace_counts["filtered_reject_count"],
            "patch_count": trace_counts["patch_count"],
            "applied_patch_count": trace_counts["applied_patch_count"],
            "error": str(exc),
        }
        try:
            trace_path = write_patient_trace(trace_dir, patient_id, trace)
            print(f"[0615][trace] patient={patient_id} path={trace_path}")
        except Exception as trace_exc:
            print(f"[0615][trace][warning] patient={patient_id} trace write failed: {trace_exc}")
        return PatientRunResult(
            patient_id=patient_id,
            summary={"error": str(exc)},
            cost_time=round(cost_time, 2),
            vote_rounds=vote_rounds,
            final_status=FINAL_STATUS_ERROR,
            accepted_reject_count=trace_counts["accepted_reject_count"],
            filtered_reject_count=trace_counts["filtered_reject_count"],
            patch_count=trace_counts["patch_count"],
            applied_patch_count=trace_counts["applied_patch_count"],
        )
    finally:
        # 不管成功还是失败，都清掉耗时统计并关闭数据库连接。
        TIME_TRACKER.clear(patient_id)
        db_conn.close()


# -----------------------------------------------------------------------------
# Batch graph nodes
# -----------------------------------------------------------------------------
# 这一组节点负责批量文件、断点续跑、并发运行 patient_graph 和保存进度。
def batch_load_input_node(state: BatchGraphState) -> BatchGraphState:
    """batch_graph 节点：读取输入 JSON。"""

    config = state["config"]
    input_data = read_json_file(config.input_file, default=None)
    if input_data is None:
        raise FileNotFoundError(f"Input file not found: {config.input_file}")
    if not isinstance(input_data, dict):
        raise ValueError(f"Input file must be a JSON object: {config.input_file}")
    print(f"[0615][batch] input records: {len(input_data)}")
    return {"input_data": input_data}


def batch_load_resume_node(state: BatchGraphState) -> BatchGraphState:
    """batch_graph 节点：读取已有输出，用于断点续跑。"""

    config = state["config"]
    results = read_json_file(config.output_file, default={})
    if not isinstance(results, dict):
        results = {}

    timing_payload = read_json_file(config.timing_file, default={})
    timing_results = {}
    if isinstance(timing_payload, dict) and isinstance(timing_payload.get("details"), dict):
        timing_results = timing_payload["details"]

    vote_stats = normalize_vote_stats(read_json_file(config.vote_file, default={}))
    if results:
        print(f"[0615][batch] resumed results: {len(results)}")
    return {"results": results, "timing_results": timing_results, "vote_stats": vote_stats}


def batch_select_pending_node(state: BatchGraphState) -> BatchGraphState:
    """batch_graph 节点：筛出本次需要处理的病人。"""

    config = state["config"]
    input_data = state["input_data"]
    results = state.get("results", {})
    patient_id_filter = set(config.patient_ids)
    pending_data: Dict[str, Any] = {}

    if config.limit is not None and config.limit <= 0:
        print("[0615][batch] limit <= 0, dry run only")
        return {"pending_data": pending_data, "processed_count": 0, "total_pending": 0}

    for patient_id, record in input_data.items():
        if patient_id_filter and patient_id not in patient_id_filter:
            continue
        if patient_id in results and "error" not in results[patient_id]:
            continue
        pending_data[patient_id] = record
        if config.limit is not None and len(pending_data) >= config.limit:
            break

    print(f"[0615][batch] pending records: {len(pending_data)}")
    return {"pending_data": pending_data, "processed_count": 0, "total_pending": len(pending_data)}


def batch_process_node(state: BatchGraphState) -> BatchGraphState:
    """batch_graph 节点：并发运行多个 patient_graph，并持续保存进度。"""

    config = state["config"]
    pending_data = state.get("pending_data", {})
    total = len(pending_data)
    if total == 0:
        print("[0615][batch] nothing to process")
        return {"processed_count": 0}

    results = state.setdefault("results", {})
    timing_results = state.setdefault("timing_results", {})
    vote_stats = state.setdefault("vote_stats", empty_vote_stats())
    processed_count = 0
    max_workers = max(1, int(config.max_workers))
    print(f"[0615][batch] start max_workers={max_workers}, max_loops={config.max_loops}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_pid = {
            executor.submit(process_single_patient_0604, pid, record, config.max_loops, config.trace_dir): pid
            for pid, record in pending_data.items()
        }
        for future in concurrent.futures.as_completed(future_to_pid):
            processed_count += 1
            pid = future_to_pid[future]
            try:
                # 正常情况：拿到单病人图的最终结果。
                patient_result = future.result()
            except Exception as exc:
                # 极端情况：连 process_single_patient_0604 的兜底都没接住，
                # 这里仍把错误写入结果文件，避免整批任务中断。
                patient_result = PatientRunResult(
                    patient_id=pid,
                    summary={"error": str(exc)},
                    cost_time=0.0,
                    vote_rounds=0,
                    final_status=FINAL_STATUS_ERROR,
                )

            results[patient_result.patient_id] = patient_result.summary
            if patient_result.cost_time > 0:
                timing_results[patient_result.patient_id] = patient_result.cost_time
            vote_stats.setdefault("details", {})[patient_result.patient_id] = {
                "rounds_executed": patient_result.vote_rounds,
                "final_status": patient_result.final_status,
                "accepted_reject_count": patient_result.accepted_reject_count,
                "filtered_reject_count": patient_result.filtered_reject_count,
                "patch_count": patient_result.patch_count,
                "applied_patch_count": patient_result.applied_patch_count,
            }

            status = "ok" if patient_result.ok else "error"
            print(
                f"[0615][batch][{processed_count}/{total}] {status} "
                f"patient={patient_result.patient_id} "
                f"time={patient_result.cost_time:.2f}s "
                f"rounds={patient_result.vote_rounds} "
                f"final_status={patient_result.final_status}"
            )
            persist_progress(state)

    print(f"[0615][batch] done: {config.output_file}")
    return {"processed_count": processed_count}


def build_batch_graph():
    """构建批处理 LangGraph：加载数据 -> 断点续跑 -> 筛选 -> 并发处理。"""

    graph = StateGraph(BatchGraphState)
    graph.add_node("load_input", batch_load_input_node)
    graph.add_node("load_resume", batch_load_resume_node)
    graph.add_node("select_pending", batch_select_pending_node)
    graph.add_node("process_patients", batch_process_node)
    graph.set_entry_point("load_input")
    graph.add_edge("load_input", "load_resume")
    graph.add_edge("load_resume", "select_pending")
    graph.add_edge("select_pending", "process_patients")
    graph.add_edge("process_patients", END)
    return graph.compile()


def get_batch_graph_app():
    """缓存 batch_graph，避免重复 compile。"""

    global _BATCH_GRAPH_APP
    if _BATCH_GRAPH_APP is None:
        _BATCH_GRAPH_APP = build_batch_graph()
    return _BATCH_GRAPH_APP


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def run_workflow(config: WorkflowConfig) -> BatchGraphState:
    """命令行入口调用的总工作流。"""

    if LANGGRAPH_AVAILABLE:
        print("[0615] running with real LangGraph")
    else:
        print(
            "[0615] langgraph import failed; running with local compatibility graph "
            f"({LANGGRAPH_IMPORT_ERROR})"
        )
    return get_batch_graph_app().invoke({"config": config})


def parse_patient_ids(values: Optional[Iterable[str]]) -> Tuple[str, ...]:
    """解析 --patient-id，支持重复传入和逗号分隔。"""

    if not values:
        return ()
    patient_ids: List[str] = []
    for value in values:
        for item in str(value).split(","):
            item = item.strip()
            if item:
                patient_ids.append(item)
    return tuple(patient_ids)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    parser = argparse.ArgumentParser(description="0615 LangGraph 多智能体流程运行器")
    parser.add_argument("--input", default=DEFAULT_INPUT_FILE, help="输入 JSON 文件")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_FILE, help="预测结果输出 JSON")
    parser.add_argument("--timing", default=DEFAULT_TIMING_FILE, help="耗时统计输出 JSON")
    parser.add_argument("--vote", default=DEFAULT_VOTE_FILE, help="投票轮次统计输出 JSON")
    parser.add_argument("--trace-dir", default=DEFAULT_TRACE_DIR, help="每个病例 trace.json 输出目录")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS, help="并发处理的病人数")
    parser.add_argument("--max-loops", type=int, default=DEFAULT_MAX_LOOPS, help="每个病人的最大投票/修订轮数")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条待处理记录，方便调试")
    parser.add_argument("--patient-id", action="append", default=None, help="指定病人 ID；可重复传入或用逗号分隔")
    return parser.parse_args()


def main() -> None:
    """脚本入口：把命令行参数转换成 WorkflowConfig 并启动图。"""

    args = parse_args()
    config = WorkflowConfig(
        input_file=Path(args.input),
        output_file=Path(args.output),
        timing_file=Path(args.timing),
        vote_file=Path(args.vote),
        trace_dir=Path(args.trace_dir),
        max_workers=args.max_workers,
        max_loops=args.max_loops,
        limit=args.limit,
        patient_ids=parse_patient_ids(args.patient_id),
    )
    run_workflow(config)


if __name__ == "__main__":
    main()
