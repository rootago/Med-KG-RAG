# -*- coding: utf-8 -*-
"""Interactive EMNLP-style demo for the 0615 LangGraph discharge-summary workflow.

This FastAPI app is intentionally a thin demo adapter:
- core agents, prompts, fields, voting policy, and Judge patch logic come from
  ``bishe0615.py``;
- this file only handles ad-hoc Excel uploads, local evidence packaging, SSE
  progress events, and UI-facing trace objects.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import re
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request


# demo_app.py 位于 project_bishe 目录下，而 bishe0615.py 在仓库根目录。
# 这里把仓库根目录临时加入 sys.path，使这个 demo 后端可以直接复用
# 0615 最新工作流的 Agent、LangGraph 节点、字段常量和 patch 规则，而不是复制一份逻辑。
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import bishe0615 as core  # noqa: E402
import kg_adapter  # noqa: E402
import neo4j_kg_rag  # noqa: E402


# FastAPI 和 Jinja2 模板初始化。模板目录固定为当前文件旁边的 templates，
# 这样无论从哪个工作目录启动 uvicorn，都能找到 demo_langgraph.html。
APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))
app = FastAPI(title="出院小结生成与多智能体审查 Demo")


# 后端内部沿用核心工作流的 Agent1/2/3/4 命名，前端展示时需要更像演示界面
# 中的角色标签，所以集中维护一个可读名称映射。
AGENT_LABELS = {
    "Agent1": "档案管理员",
    "Agent2": "临床病程医生",
    "Agent3": "特殊检查提取员",
    "Agent4": "检验结果录入员",
}

# 出院小结字段展示顺序。最终 summary 是 dict；显式顺序能保证前端中间栏
# 每次都以病案首页常见顺序呈现，便于盲审和字段级解释定位。
FIELD_ORDER = [
    core.SEX,
    core.AGE,
    core.HOSPITAL_NO,
    core.PATHOLOGY_NO,
    core.ADM_DATE,
    core.DIS_DATE,
    core.ADM_COND,
    core.PHYSICAL,
    core.DIAG_IN,
    core.LABS,
    core.EXAMS,
    core.COURSE,
    core.DIAG_OUT,
    core.COND_OUT,
    core.ADVICE,
    core.SIGNATURE,
]

# UI 展示层的“责任模块”映射。它和核心工作流的 AGENT_TO_KEYS 不完全相同：
# AGENT_TO_KEYS 表示“哪些字段进入投票/Judge 修订范围”，而这里表示“哪个
# Agent 负责生成/抽取这个字段”。例如性别、年龄由 Agent1 抽取，但不进入
# 多轮反对-Judge patch，因此不能再显示成“非投票字段”。
FIELD_MODULES: Dict[str, Dict[str, str]] = {}
for _field in [
    core.SEX,
    core.AGE,
    core.HOSPITAL_NO,
    core.PATHOLOGY_NO,
    core.ADM_DATE,
    core.DIS_DATE,
    core.ADM_COND,
    core.PHYSICAL,
    core.DIAG_IN,
    core.DIAG_OUT,
    core.COND_OUT,
    core.ADVICE,
    core.SIGNATURE,
]:
    FIELD_MODULES[_field] = {"agent": "Agent1", "category": "档案", "category_key": "archive"}
FIELD_MODULES[core.COURSE] = {"agent": "Agent2", "category": "诊疗经过", "category_key": "course"}
FIELD_MODULES[core.EXAMS] = {"agent": "Agent3", "category": "特殊检查", "category_key": "exam"}
FIELD_MODULES[core.LABS] = {"agent": "Agent4", "category": "检验结果", "category_key": "lab"}

VOTED_FIELDS = set(core.LONG_TO_SHORT_FIELD)

REQUIRED_QC_FIELDS = [
    field for field in FIELD_ORDER if field != core.PATHOLOGY_NO
]

AGENT_MODULES = {
    "Agent1": {"category": "档案", "category_key": "archive"},
    "Agent2": {"category": "诊疗经过", "category_key": "course"},
    "Agent3": {"category": "特殊检查", "category_key": "exam"},
    "Agent4": {"category": "检验结果", "category_key": "lab"},
}


def json_safe(value: Any) -> Any:
    """把 LangGraph 中间状态转换成可 JSON 序列化的数据。

    核心工作流的 state 里会出现 set、tuple、Path、Timestamp、NaN 等对象；
    SSE 推给浏览器前必须统一转成普通 dict/list/str，否则 json.dumps 会失败。
    """

    # 基础标量直接返回；NaN/Inf 在 JSON 中容易导致前端解析不一致，置空。
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return ""
        return value
    # LangGraph state 中 passed_agents、allowed_fields_to_fix 是 set，
    # 前端只需要展示，因此统一转成列表。
    if isinstance(value, (set, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    # 常见的路径/时间类型转字符串，保留足够的信息用于审计展示。
    if isinstance(value, (Path, datetime, pd.Timestamp)):
        return str(value)
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value)


def sse(payload: Dict[str, Any]) -> str:
    """把一个事件 payload 包装成 Server-Sent Events 协议格式。

    前端用 fetch 读取流式响应；每个事件必须以 ``data: ...\n\n`` 结尾，
    浏览器端才能按事件块切开并逐条渲染。
    """

    return f"data: {json.dumps(json_safe(payload), ensure_ascii=False)}\n\n"


def preview_text(text: Any, limit: int = 220) -> str:
    """生成证据/字段预览文本，避免时间线和卡片被超长病历撑开。"""

    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def parse_date_only(value: Any) -> str:
    """从 Excel 单元格或字符串中规范化日期为 YYYY-MM-DD。

    上传文件里日期可能是 Excel datetime、pandas Timestamp、普通字符串、
    带中文年月日的文本，甚至是空值；这个函数尽量宽松解析，失败时返回
    原字符串前 10 位，保证时间线仍然能展示。
    """

    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.strftime("%Y-%m-%d")
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "nat", "none"}:
        return ""
    match = re.search(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})", raw)
    if match:
        year, month, day = match.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    try:
        parsed = pd.to_datetime(raw, errors="coerce")
        if not pd.isna(parsed):
            return parsed.strftime("%Y-%m-%d")
    except Exception:
        pass
    return raw[:10]


def find_any_date_in_text(text: Any) -> str:
    """在任意文本中找第一处日期，用作病程/查房记录的兜底记录时间。"""

    raw = str(text or "")
    match = re.search(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})", raw)
    if not match:
        return ""
    year, month, day = match.groups()
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def extract_date_from_start(text: Any) -> str:
    """优先从文档开头提取日期。

    病程记录常把记录时间放在开头；只看前 120 个字符可以减少误把正文中
    的历史日期当作本条记录时间。
    """

    raw = str(text or "").strip()[:120]
    return find_any_date_in_text(raw)


def normalize_text_for_compare(text: Any) -> str:
    """统一换行和空白字符。

    Excel 导出的 Word 文本常带 ``_x000D_`` 或混合换行符；清洗后既方便
    Agent prompt 阅读，也方便盲审对比时抽取“诊疗经过”段落。
    """

    text = str(text or "")
    text = text.replace("_x000D_", "\n").replace("\r\n", "\n").replace("\r", "\n")
    # Excel/Word 导出时常把换行残留成 ?r 或 ？r。这里参考
    # extract_integrated_data.py 的 clean_text 逻辑，把它们恢复成换行，
    # 避免“1.xxx?r2.xxx”粘成一整行影响 Agent 阅读。
    text = re.sub(r"[?？]r", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_text(text: Any, doc_type: str = "") -> str:
    """按 ``extract_integrated_data.py`` 的规则清洗病历正文。

    这个函数用于构造进入 demo/Agent 的 ``data_content``，因此优先和
    批量预处理保持一致；前端展示和终稿兜底仍可用 normalize_text_for_compare。
    """

    if text is None:
        return ""
    try:
        if pd.isna(text):
            return ""
    except Exception:
        pass
    text = str(text)

    # 和 extract_integrated_data.py 对齐：_x000D_ 变换行，?r/？r 直接移除。
    text = text.replace("_x000D_", "\n")
    text = text.replace("?r", "").replace("？r", "")

    # 将“姓 名”“住 院 号”这类 Word 表格抽取后被拆开的字段名合并，
    # 避免 Agent 在基础信息抽取时被格式噪声干扰。
    replacements = [
        (r"姓\s*名", "姓名"),
        (r"性\s*别", "性别"),
        (r"年\s*龄", "年龄"),
        (r"科\s*别", "科别"),
        (r"住\s*院\s*号", "住院号"),
        (r"职\s*业", "职业"),
        (r"出\s*生\s*地", "出生地"),
        (r"婚\s*否", "婚否"),
        (r"民\s*族", "民族"),
        (r"日\s*期", "日期"),
        (r"床\s*号", "床号"),
        (r"病\s*理\s*号", "病理号"),
        (r"X\s*光\s*号", "X光号"),
        (r"体\s*格\s*检\s*查", "体格检查"),
    ]
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)

    # 和 extract_integrated_data.py 保持一致：字段里的入院/出院时间只保留日期，
    # 不把 HH:MM:SS 带进 prompt 和展示。
    text = re.sub(
        r"(入院时间|出院时间|死亡时间)([：:])\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2})(?:\s+\d{1,2}:\d{1,2}(?::\d{1,2})?)?",
        r"\1\2\3",
        text,
    )

    # 删除姓名、床号、科别等与出院小结正文无关或可能涉及隐私的表头行，
    # 同时压缩连续空白，让后续 prompt 更紧凑。
    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # 与 extract_integrated_data.py 对齐：这些表头/隐私行不进入 prompt。
        # 既过滤“姓名：张三”，也过滤“姓名 张三”这类冒号缺失的导出形态。
        if line.startswith("姓名") or "姓名：" in line or "姓名:" in line:
            continue
        if line.startswith("床号") or "床号：" in line or "床号:" in line:
            continue
        if line.startswith("科别") or "科别：" in line or "科别:" in line:
            continue
        if line.startswith("X光") or "X光号：" in line or "X光号:" in line:
            continue
        line = re.sub(r" +", " ", line)
        cleaned_lines.append(line)
    result = "\n".join(cleaned_lines)
    return re.sub(r"\n+", "\n", result).strip()


def collect_patient_ids(dfs: Iterable[pd.DataFrame]) -> List[str]:
    """从多份上传表格的第一列收集患者 ID。

    demo 只支持单病人交互式演示；如果四份文件混入多个 ID，后端会拒绝运行，
    防止不同患者证据串在一起导致 demo 结论不可解释。
    """

    ids = set()
    for df in dfs:
        if df is None or df.empty:
            continue
        for value in df.iloc[:, 0].dropna().tolist():
            patient_id = str(value).strip()
            if patient_id and patient_id.lower() not in {"nan", "none"}:
                ids.add(patient_id)
    return sorted(ids)


ExcelSource = Tuple[str, pd.DataFrame]


def collect_patient_ids_from_sources(sources: Iterable[ExcelSource]) -> List[str]:
    """从入院/首次病程/查房文件中收集住院号。

    根目录 ``extract_integrated_data.py`` 的文本病历表都是 A 列为住院号，
    而检查、检验表可能把住院号放在 D 列甚至其他列。demo 的单病人判定
    只依赖文本病历源，避免把检验报告单号误认为患者 ID。
    """

    ids = set()
    for _, df in sources:
        if df is None or df.empty:
            continue
        for value in df.iloc[:, 0].dropna().tolist():
            patient_id = clean_cell(value)
            if patient_id:
                ids.add(patient_id)
    return sorted(ids)


def row_value(row: pd.Series, index: int) -> str:
    """安全读取一行中的某列，统一处理越界和 NaN。"""

    if index >= len(row):
        return ""
    value = row.iloc[index]
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def clean_cell(value: Any) -> str:
    """把 Excel 单元格规范成普通字符串。

    这段逻辑参考根目录 ``extract_integrated_data.py``：空值、NaN、None、
    null 统一视为空串；整数型浮点数去掉 ``.0``，避免住院号或报告号展示成
    ``12345.0``。后面的结构化检验/检查读取都走这个入口。
    """

    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:
            return ""
        if value.is_integer():
            return str(int(value))
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null", "nat"}:
        return ""
    return text


def is_effective_cell(value: Any) -> bool:
    """判断单元格是否是真正有内容，而不是空值或占位横线。"""

    text = clean_cell(value)
    return bool(text) and text != "-"


def first_nonempty(*values: Any) -> str:
    """按顺序返回第一个非空单元格文本，用于兼容不同 Excel 列布局。"""

    for value in values:
        text = clean_cell(value)
        if text:
            return text
    return ""


def row_matches_patient(row: pd.Series, target_id: str, indexes: Iterable[int]) -> bool:
    """判断一行在指定列中是否包含当前演示病人的住院号。"""

    target = clean_cell(target_id)
    return any(clean_cell(row_value(row, index)) == target for index in indexes)


def format_lab_result_value(result: Any, unit: Any = "", flag: Any = "") -> str:
    """格式化结构化检验结果。

    这和 ``extract_integrated_data.py`` 的 ``format_lab_result`` 对齐：
    结果值 + 单位 + 高低标记组合成 ``12.3mmol/L ↑`` 这种形式；H/L 会转换为
    上下箭头，空值和 ``-`` 不进入证据。
    """

    result_text = clean_cell(result)
    if not result_text or result_text == "-":
        return ""
    unit_text = clean_cell(unit)
    if unit_text == "-":
        unit_text = ""
    flag_text = clean_cell(flag).upper().replace(".", "")
    arrow = {"H": "↑", "L": "↓"}.get(flag_text, "")
    value = f"{result_text}{unit_text}"
    return f"{value} {arrow}".strip() if arrow else value


def normalize_susceptibility_result(result: Any) -> str:
    """把药敏/微生物结果归一化成短标签，参考预处理脚本。"""

    mapping = {
        "敏感": "S",
        "耐药": "R",
        "中介": "I",
        "剂量依赖性敏感": "SDD",
        "阳性": "+",
        "阳性.": "+",
        "阴性": "-",
    }
    text = clean_cell(result)
    return mapping.get(text, text)


def dedupe_keep_order(values: Iterable[str]) -> List[str]:
    """按原始顺序去重。

    微生物/药敏报告里同一个药名可能重复出现；批量预处理脚本保留首次出现
    的顺序，这里照做，避免网页 demo 的证据字符串和批处理输入不同。
    """

    seen = set()
    result = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def split_susceptibility_groups(entries: List[str], group_count: int) -> List[List[str]]:
    """把同一报告单中的药敏结果拆给多个菌名。

    ``药敏结果.xlsx`` 没有细菌列；``extract_integrated_data.py`` 的规则是：
    如果同一个药名在同一报告单内重新出现，就视作进入下一个菌的药敏组。
    """

    if group_count <= 1:
        return [dedupe_keep_order(entries)]

    groups: List[List[str]] = []
    current: List[str] = []
    seen_drugs = set()
    for entry in entries:
        drug = entry.split(" ", 1)[0]
        if current and drug in seen_drugs:
            groups.append(dedupe_keep_order(current))
            current = []
            seen_drugs = set()
        current.append(entry)
        seen_drugs.add(drug)
    if current:
        groups.append(dedupe_keep_order(current))

    if len(groups) == group_count:
        return groups
    if len(groups) == 1:
        return groups * group_count
    return [dedupe_keep_order(entries) for _ in range(group_count)]


def normalize_ecg_pft_name(value: Any) -> str:
    """归一化心电/肺功能检查项目名，完全对齐批量预处理脚本。"""

    text = clean_cell(value)
    if not text:
        return ""
    if "电脑多导联心电图" in text or "全信息记录分析系统" in text:
        return "常规心电图"
    if "常规肺功能" in text:
        return "肺功能"
    return text


def is_placeholder_exam_name(value: Any) -> bool:
    """判断检查项目/部位是否只是占位符。"""

    text = clean_cell(value)
    return not text or text in {"-", "—", "--"}


def first_keyword_position(text: str, keywords: Iterable[str]) -> Optional[int]:
    """返回一组关键词在文本中最早出现的位置；没有命中则返回 None。"""

    positions = [text.find(keyword) for keyword in keywords if keyword in text]
    return min(positions) if positions else None


def infer_ultrasound_exam_names(finding: Any, conclusion: Any) -> Tuple[str, str]:
    """根据超声/内镜/病理正文推断检查部位和项目名。

    补充检查表里部分行的项目名是空值或与正文不匹配；批量预处理脚本会从
    所见/结论中识别“心脏彩超、下肢静脉、病理检查”等真实项目。demo
    也走同一组关键词，保证前后端输入和批处理一致。
    """

    text = f"{finding}\n{conclusion}"
    candidates: List[Tuple[int, str, str]] = []

    def add_if_seen(part: str, project: str, keywords: List[str]) -> None:
        pos = first_keyword_position(text, keywords)
        if pos is not None:
            candidates.append((pos, part, project))

    add_if_seen(
        "超声心动图",
        "经体表心脏彩超+心功能测定+组织多普勒",
        ["二维超声+彩色多普勒", "左室收缩功能", "左室舒张功能", "二尖瓣", "三尖瓣"],
    )
    add_if_seen("颈部血管", "颈动脉、椎动脉", ["颈动脉", "椎动脉"])
    add_if_seen("四肢血管", "下肢动脉", ["下肢动脉"])
    add_if_seen("四肢血管", "下肢静脉", ["下肢静脉"])
    add_if_seen("浅表器官", "甲状腺及颈部淋巴结", ["甲状腺", "颈部淋巴结"])
    add_if_seen(
        "病理",
        "病理检查",
        ["送检标本", "镜下", "病理", "免疫组化", "上皮内病变", "恶性病变", "浸润性癌", "腺癌", "鳞状细胞癌", "切缘", "炎细胞", "脂肪坏死"],
    )
    add_if_seen(
        "内镜",
        "内镜检查",
        ["胃镜", "肠镜", "结肠", "内痔", "距肛缘", "EMR", "APC", "息肉EMR", "结肠黑"],
    )

    has_abdomen = first_keyword_position(text, ["肝脏", "胆囊", "胰腺", "脾脏"]) is not None
    has_urinary = first_keyword_position(text, ["肾脏", "输尿管", "膀胱", "前列腺", "右肾", "左肾"]) is not None
    if has_abdomen and has_urinary:
        pos = first_keyword_position(text, ["肝脏", "胆囊", "胰腺", "脾脏", "肾脏", "右肾", "左肾", "前列腺"])
        candidates.append((pos or 0, "腹部,泌尿系", "肝脏、胆囊、胰腺、脾脏;双肾、输尿管、膀胱、前列腺（经腹部）"))
    elif has_abdomen:
        pos = first_keyword_position(text, ["肝脏", "胆囊", "胰腺", "脾脏"])
        candidates.append((pos or 0, "腹部", "肝脏、胆囊、胰腺、脾脏"))
    elif has_urinary:
        pos = first_keyword_position(text, ["肾脏", "输尿管", "膀胱", "前列腺", "右肾", "左肾"])
        candidates.append((pos or 0, "泌尿系", "双肾、输尿管、膀胱、前列腺（经腹部）"))

    candidates.sort(key=lambda item: item[0])
    parts = dedupe_keep_order(part for _, part, _ in candidates)
    projects = dedupe_keep_order(project for _, _, project in candidates)
    return "、".join(parts), ";".join(projects)


def exam_name_matches_text(value: Any, finding: Any, conclusion: Any) -> bool:
    """判断表格里的检查名是否能在正文中找到对应词。"""

    text = f"{finding}\n{conclusion}"
    name = clean_cell(value)
    if is_placeholder_exam_name(name):
        return False
    tokens = [token for token in re.split(r"[;；、,，/（）()\s]+", name) if len(token) >= 2]
    return any(token in text for token in tokens)


def nearest_exam_name(records: List[Dict[str, str]], index: int, field: str) -> str:
    """用同一患者相邻行的检查项目/部位补齐空占位。"""

    current = records[index]
    best = None
    best_distance = None
    for other_index, other in enumerate(records):
        if other_index == index or other["pid"] != current["pid"]:
            continue
        value = other.get(field, "")
        if is_placeholder_exam_name(value):
            continue
        distance = abs(other_index - index)
        if best_distance is None or distance < best_distance:
            best = value
            best_distance = distance
    return best or ""


def is_timestamp_like(text: Any) -> bool:
    """判断一个单元格是否基本只是日期/时间。

    这个函数专门修复截图里的问题：某些 Excel 行在“文档内容”右侧第一格是
    ``2022-07-20 23:51:00``，如果误当正文，就会让时间线只剩日期。
    """

    raw = normalize_text_for_compare(text)
    compact = re.sub(r"\s+", " ", raw).strip()
    if not compact:
        return True
    date_time_pattern = (
        r"\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}"
        r"(?:[日号])?"
        r"(?:\s+\d{1,2}:\d{1,2}(?::\d{1,2})?)?"
    )
    return bool(re.fullmatch(date_time_pattern, compact))


def content_cell_score(text: Any) -> int:
    """给候选正文单元格打分，分数越高越像病历正文。

    评分只用于选择 Excel 行里哪一格是正文，不参与医学判断。
    日期/时间单元格会被强烈惩罚；包含“患者、入院、查体、诊断、治疗”等
    病历关键词和较多中文字符的单元格会优先。
    """

    raw = normalize_text_for_compare(text)
    if not raw or raw.lower() in {"nan", "none", "nat"}:
        return -10_000
    if is_timestamp_like(raw):
        return -5_000

    chinese_count = len(re.findall(r"[\u4e00-\u9fff]", raw))
    newline_count = raw.count("\n")
    score = len(raw) + chinese_count * 2 + newline_count * 8
    medical_keywords = [
        "患者", "入院", "出院", "查体", "诊断", "治疗", "病史", "主诉",
        "查房", "今日", "目前", "医嘱", "神志", "咳", "痛", "发热",
    ]
    if any(keyword in raw for keyword in medical_keywords):
        score += 120
    if chinese_count < 4 and len(raw) < 20:
        score -= 120
    return score


def best_content_cell(row: pd.Series, start_index: int = 1, label: str = "文档内容") -> str:
    """从一行 Excel 中选择最像正文的单元格。

    旧实现只取“文档内容”右边相邻格，容易误取时间列。新逻辑会：
    1. 找到“文档内容”标签后，扫描它右侧所有单元格；
    2. 若没找到标签，就从 start_index 开始扫描；
    3. 用 content_cell_score 选出最像病历正文的一格。
    """

    cells = [row_value(row, i) for i in range(len(row))]
    search_start = start_index
    for idx, cell in enumerate(cells[:-1]):
        if cell == label:
            search_start = idx + 1
            break

    candidates = cells[search_start:]
    if not candidates:
        return ""
    best = max(candidates, key=content_cell_score)
    return best if content_cell_score(best) > 0 else ""


def content_immediately_after_label(row: pd.Series, label: str = "文档内容") -> str:
    """严格读取 ``文档内容`` 标签右侧相邻单元格。

    这和根目录 ``extract_integrated_data.py`` 的读取规则一致：
    - 首次病程录/查房记录：C列是 ``文档内容``，D列是完整正文；
    - 入院记录：D列是 ``文档内容``，E列是完整正文；
    - 出院小结盲审也可能是 C/D 结构。

    只要找到标签，就直接取右边一格，不再把其他“主诉/查体/诊断”等分段
    合并进去，避免重复证据。
    """

    cells = [row_value(row, i) for i in range(len(row))]
    for idx, cell in enumerate(cells[:-1]):
        if clean_cell(cell) == label:
            return clean_cell(cells[idx + 1])
    return ""


def has_content_label(row: pd.Series, label: str = "文档内容") -> bool:
    """判断一行是否包含 ``文档内容`` 标签。"""

    return any(clean_cell(row_value(row, i)) == label for i in range(len(row)))


def is_meaningful_note_text(text: Any) -> bool:
    """过滤掉只有时间戳或极短噪声的文本病历记录。"""

    cleaned = clean_text(text)
    if not cleaned or is_timestamp_like(cleaned):
        return False
    chinese_count = len(re.findall(r"[\u4e00-\u9fff]", cleaned))
    return chinese_count >= 6 or len(cleaned) >= 24


def content_after_label(row: pd.Series, label: str = "文档内容") -> str:
    """在一行里寻找“文档内容”标签，并返回右侧正文。

    优先严格取标签右侧相邻格，和 ``extract_integrated_data.py`` 对齐；
    只有完全找不到标签时，才使用 best_content_cell 作为异常格式兜底。
    """

    if has_content_label(row, label):
        return content_immediately_after_label(row, label)
    return best_content_cell(row, start_index=1, label=label)


def longest_content_cell(row: pd.Series, start_index: int = 1) -> str:
    """当找不到明确标签时，选择最像正文的单元格作为兜底。

    这不是医学逻辑，只是上传文件格式不完全一致时的容错策略。
    """

    return best_content_cell(row, start_index=start_index, label="__missing_label__")


def infer_admission_source(row: pd.Series, content: str) -> str:
    """判断第一份上传文件更像“首次病程录”还是“入院记录”。

    ScopeRAGEngine 会根据来源名称决定归入档案域、病程域或检查检验域；这里尽量从前几列
    和正文开头嗅探关键词，无法判断时默认首次病程录。
    """

    joined = " ".join(row_value(row, i) for i in range(min(len(row), 6)))
    probe = f"{joined} {content[:120]}"
    if "首次病程" in probe:
        return "首次病程录"
    if "入院" in probe:
        return "入院记录"
    return "首次病程录"


def infer_note_source(filename: str, row: pd.Series, content: str, default_source: str) -> str:
    """根据文件名、文档名和正文判断文本病历来源。

    单病人 Excel 常见列结构是：住院号、文档名称、文档段名称、文档段内容。
    这里用文件名和文档名称优先判断，避免把入院记录误放进首次病程录。
    """

    probe = f"{filename} {row_value(row, 1)} {content[:80]}"
    if "查房" in default_source or "查房" in probe:
        return "查房记录"
    if "首次病程" in probe:
        return "首次病程录"
    if "入院记录" in probe or ("入院" in probe and "首次病程" not in probe):
        return "入院记录"
    return default_source or infer_admission_source(row, content)


def build_segmented_note_records(
    sources: List[ExcelSource],
    target_id: str,
    default_source: str,
) -> List[Dict[str, Any]]:
    """读取首次病程录/查房记录中的完整正文。

    与根目录 ``extract_integrated_data.py`` 对齐：首次病程录和查房记录
    优先只取 ``文档段名称 = 文档内容`` 的行，因为这类行已经是完整文书；
    其他“主诉/查体/诊断”等分段只是同一正文的拆分视图，不能再合并进去，
    否则会造成重复证据。

    只有遇到异常导出文件、完全没有“文档内容”行时，才 fallback 到按文档名
    合并分段。查房记录里的“操作时间”列是导出/操作时间，不是临床记录日期，
    因此不作为 timeline 日期使用。
    """

    records: List[Dict[str, Any]] = []

    for filename, df in sources:
        preferred_records: List[Dict[str, Any]] = []
        groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for _, row in df.iterrows():
            if not row_matches_patient(row, target_id, [0]):
                continue

            doc_name = clean_cell(row_value(row, 1)) or Path(filename).stem
            section_name = clean_cell(row_value(row, 2))
            # 只要这一行有“文档内容”标签，就直接取标签右侧相邻格。
            # 这同时覆盖首次病程录/查房记录的 C->D 和入院记录的 D->E。
            direct_content = content_immediately_after_label(row)
            if direct_content:
                raw_content = direct_content
                is_preferred_full_text = True
            elif has_content_label(row):
                raw_content = ""
                is_preferred_full_text = True
            else:
                raw_content = clean_cell(row_value(row, 3)) or best_content_cell(row, start_index=2)
                is_preferred_full_text = False

            cleaned = clean_text(raw_content, default_source)
            if not is_meaningful_note_text(cleaned):
                continue

            source = infer_note_source(filename, row, cleaned, default_source)
            if is_preferred_full_text:
                doc_date = extract_date_from_start(cleaned) or find_any_date_in_text(cleaned)
                preferred_records.append({"来源": source, "记录时间": doc_date, "内容": cleaned})
                continue

            key = (source, doc_name)
            group = groups.setdefault(key, {"source": source, "doc_name": doc_name, "segments": []})
            if section_name and section_name != "文档内容":
                segment_text = f"{section_name}：{cleaned}"
            else:
                segment_text = cleaned
            if segment_text not in group["segments"]:
                group["segments"].append(segment_text)

        if preferred_records:
            records.extend(preferred_records)
            continue

        for group in groups.values():
            content = "\n".join(group["segments"]).strip()
            if not content:
                continue
            doc_date = extract_date_from_start(content) or find_any_date_in_text(content)
            records.append({"来源": group["source"], "记录时间": doc_date, "内容": content})

    return records


def build_data_content(
    adm_sources: List[ExcelSource],
    round_sources: List[ExcelSource],
    exam_sources: List[ExcelSource],
    lab_sources: List[ExcelSource],
    target_id: str,
) -> List[Dict[str, Any]]:
    """把上传的单病人 Excel 转成 0615 patient_record 所需的 ``数据内容``。

    这是 demo_app 与 bishe0615 的核心适配函数。0615 的 LangGraph 节点只
    认统一结构：
    - 文本病历：``来源``、``记录时间``、``内容``
    - 检查报告：``来源``、``时间``、``检查项目``、``检查结论``
    - 检验报告：``来源``、``时间``、``检验项目``、``指标数据``

    所以后端只在这里吸收 Excel 格式差异，后续 Agent 完全复用核心工作流。
    ``*_sources`` 是 ``(文件名, DataFrame)`` 列表；这样目录上传时可以同时
    接收“首次病程录 + 入院记录”、多份检查表和多份检验补充表。
    """

    data_content: List[Dict[str, Any]] = []
    seen_records = set()

    def append_record(record: Dict[str, Any]) -> None:
        """追加记录并去重，避免同一条查房记录在时间线里重复刷屏。"""

        source = str(record.get("来源", ""))
        date = str(record.get("记录时间") or record.get("时间") or "")
        content = serialize_record(record)
        key = (source, date, re.sub(r"\s+", " ", content).strip()[:600])
        if key in seen_records:
            return
        seen_records.add(key)
        data_content.append(record)

    # 1. 首次病程录/入院记录：用于 Agent1 的基础档案抽取，也给 Agent2
    # 提供诊疗经过的开端信息。优先只取“文档内容”完整正文行；没有完整
    # 正文行的异常导出，才 fallback 合并分段。
    for record in build_segmented_note_records(adm_sources, target_id, "首次病程录"):
        append_record(record)

    # 2. 查房记录：用于病程演变、诊疗经过、尾部医师签名/出院情况等证据。
    # 这里同样优先只取“文档内容”完整正文行；不使用“操作时间”列，因为
    # 它是导出时间，不是临床查房日期。
    for record in build_segmented_note_records(round_sources, target_id, "查房记录"):
        append_record(record)

    # 3. 特殊检查报告：影像、心电图、内镜、病理等，主要服务 Agent3。
    # 对补充文件严格按 extract_integrated_data.py 的三套列号读取：
    # 超声/内镜/病理、放射、心电肺功能分别有不同的“部位/项目/结论”列。
    def exam_config_for_filename(filename: str) -> Optional[Dict[str, Any]]:
        """根据文件名选择补充检查表的列号和后处理规则。"""

        probe = filename.lower()
        if any(keyword in probe for keyword in ["超声", "内镜", "病理"]):
            return {
                "field_indexes": {"pid": 3, "date": 10, "part": 23, "project": 24, "finding": 26, "conclusion": 27},
                "normalizer": None,
                "inferer": infer_ultrasound_exam_names,
            }
        if "放射" in probe:
            return {
                "field_indexes": {"pid": 3, "date": 10, "part": 22, "project": 24, "finding": 26, "conclusion": 27},
                "normalizer": None,
                "inferer": None,
            }
        if "心电" in probe or "肺功能" in probe:
            return {
                "field_indexes": {"pid": 3, "date": 10, "part": 23, "project": 24, "finding": 26, "conclusion": 28},
                "normalizer": normalize_ecg_pft_name,
                "inferer": None,
            }
        return None

    for filename, df in exam_sources:
        config = exam_config_for_filename(filename)
        if config:
            field_indexes = config["field_indexes"]
            normalizer = config["normalizer"]
            inferer = config["inferer"]
            records: List[Dict[str, str]] = []
            for _, row in df.iterrows():
                if not row_matches_patient(row, target_id, [field_indexes["pid"]]):
                    continue

                part = clean_cell(row_value(row, field_indexes["part"]))
                project = clean_cell(row_value(row, field_indexes["project"]))
                if normalizer:
                    part = normalizer(part)
                    project = normalizer(project)

                records.append(
                    {
                        "pid": target_id,
                        "date": parse_date_only(row_value(row, field_indexes["date"])),
                        "part": part,
                        "project": project,
                        "finding": clean_text(row_value(row, field_indexes["finding"])),
                        "conclusion": clean_text(row_value(row, field_indexes["conclusion"])),
                    }
                )

            for index, record in enumerate(records):
                part = record["part"]
                project = record["project"]
                finding = record["finding"]
                conclusion = record["conclusion"]

                if inferer:
                    inferred_part, inferred_project = inferer(finding, conclusion)
                    if inferred_part and (is_placeholder_exam_name(part) or not exam_name_matches_text(part, finding, conclusion)):
                        part = inferred_part
                    if inferred_project and (is_placeholder_exam_name(project) or not exam_name_matches_text(project, finding, conclusion)):
                        project = inferred_project

                if is_placeholder_exam_name(part):
                    part = nearest_exam_name(records, index, "part")
                if is_placeholder_exam_name(project):
                    project = nearest_exam_name(records, index, "project")

                if not any([project, part, finding, conclusion]):
                    continue
                append_record(
                    {
                        "来源": "检查报告",
                        "时间": record["date"],
                        "检查项目": project,
                        "部位": part,
                        "检查所见": finding,
                        "检查结论": conclusion,
                    }
                )
            continue

        # 旧 demo 宽表兜底：A列=住院号，后续列尽量按原界面格式读取。
        for _, row in df.iterrows():
            legacy = row_matches_patient(row, target_id, [0])
            if not legacy:
                continue
            date_text = parse_date_only(row_value(row, 2))
            part = ""
            project = first_nonempty(row_value(row, 3), row_value(row, 2))
            finding = clean_text(row_value(row, 5))
            conclusion = clean_text(row_value(row, 6)) or clean_text(longest_content_cell(row, 4))
            if not any([project, part, finding, conclusion]):
                continue
            append_record(
                {
                    "来源": "检查报告",
                    "时间": date_text,
                    "检查项目": project,
                    "部位": part,
                    "检查所见": finding,
                    "检查结论": conclusion,
                }
            )

    # 4. 检验报告：兼容两类来源。
    # - 旧 demo 表：A列=住院号，第5列之后直接是指标列；
    # - extract 补充表：D列=住院号，H列=日期，J/K/L/M/O/P 组成
    #   报告项目、指标、结果、单位、高低标记。微生物和药敏也尽量保留。
    lab_groups: Dict[Tuple[str, str, str], Dict[str, str]] = {}
    drug_by_report: Dict[str, List[str]] = defaultdict(list)
    drug_report_meta: Dict[str, Dict[str, str]] = {}
    micro_reports: Dict[str, Dict[str, Any]] = {}
    micro_file_seen = False

    def add_lab_metric(date_text: str, project: str, report_id: str, indicator: str, value: str) -> None:
        """向同一张检验报告聚合指标，并处理同名指标多值。"""

        indicator = clean_cell(indicator)
        value = clean_cell(value)
        if not indicator or not value:
            return
        key = (date_text or "", project or "检验报告", report_id or f"local-{len(lab_groups) + 1}")
        metrics = lab_groups.setdefault(key, {})
        if indicator in metrics and metrics[indicator] != value:
            suffix = 2
            new_indicator = f"{indicator}_{suffix}"
            while new_indicator in metrics:
                suffix += 1
                new_indicator = f"{indicator}_{suffix}"
            indicator = new_indicator
        metrics[indicator] = value

    for filename, df in lab_sources:
        filename_probe = filename.lower()
        if "微生物" in filename_probe:
            micro_file_seen = True

        for _, row in df.iterrows():
            # 药敏结果.xlsx：先按报告单号收集，等微生物表给出菌名后再组合。
            if "药敏" in filename_probe and row_matches_patient(row, target_id, [3]):
                report_id = clean_cell(row_value(row, 0))
                pid = clean_cell(row_value(row, 3))
                drug = clean_cell(row_value(row, 7))
                result = normalize_susceptibility_result(row_value(row, 8))
                if not report_id or not pid or not drug or not result:
                    continue
                entry = f"{drug} {result}"
                if entry not in drug_by_report[report_id]:
                    drug_by_report[report_id].append(entry)
                drug_report_meta.setdefault(report_id, {"pid": pid, "date": parse_date_only(row_value(row, 1))})
                continue

            # 微生物.xlsx：D列住院号，H列日期，I列菌名。
            if "微生物" in filename_probe and row_matches_patient(row, target_id, [3]):
                report_id = clean_cell(row_value(row, 0))
                date_text = parse_date_only(row_value(row, 7))
                bacterium = clean_cell(row_value(row, 8))
                if not report_id or not is_effective_cell(bacterium):
                    continue
                record = micro_reports.setdefault(report_id, {"pid": target_id, "date": date_text, "bacteria": []})
                if bacterium not in record["bacteria"]:
                    record["bacteria"].append(bacterium)
                continue

            # 结构化检验报告.xlsx：D列住院号，H列日期，J/K 是项目，
            # L列指标，M列结果，O列单位，P列高低标记。
            if row_matches_patient(row, target_id, [3]) and len(row) > 15:
                report_id = clean_cell(row_value(row, 0))
                date_text = parse_date_only(row_value(row, 7))
                project = first_nonempty(row_value(row, 10), row_value(row, 9), "检验报告")
                indicator = clean_cell(row_value(row, 11))
                value = format_lab_result_value(row_value(row, 12), row_value(row, 14), row_value(row, 15))
                add_lab_metric(date_text, project, report_id, indicator, value)
                continue

            # 旧 demo 表：A列住院号，后续列名即指标名。
            if row_matches_patient(row, target_id, [0]):
                date_text = parse_date_only(row_value(row, 2))
                project = first_nonempty(row_value(row, 3), "检验报告")
                for col_name, value in row.iloc[4:].items():
                    value_text = clean_cell(value)
                    if value_text:
                        add_lab_metric(date_text, project, "", str(col_name), value_text)

    # 微生物和药敏的组合规则照搬 extract_integrated_data.py：
    # 同一报告单内，菌名作为指标名，值为该菌对应的一组药敏结果。
    metrics_by_day: Dict[Tuple[str, str], Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    used_drug_reports = set()
    for report_id, report in micro_reports.items():
        bacteria = report.get("bacteria", [])
        if not bacteria:
            continue

        drug_groups = split_susceptibility_groups(drug_by_report.get(report_id, []), len(bacteria))
        used_drug_reports.add(report_id)
        day_key = (report.get("pid", target_id), report.get("date", ""))
        for bacterium, drug_entries in zip(bacteria, drug_groups):
            if drug_entries:
                metrics_by_day[day_key][bacterium].extend(drug_entries)
            else:
                metrics_by_day[day_key].setdefault(bacterium, [])

    for (_pid, date_text), bacteria_map in sorted(metrics_by_day.items()):
        metrics = {}
        for bacterium, drug_entries in bacteria_map.items():
            metrics[bacterium] = "，".join(dedupe_keep_order(drug_entries))
        append_record(
            {
                "来源": "检验报告",
                "时间": date_text,
                "检验项目": "微生物检验报告",
                "指标数据": metrics,
            }
        )

    # 如果微生物表存在但某些药敏报告找不到对应菌名，批处理脚本仍把它作为
    # “药敏检验报告”保留，避免丢失证据。
    if micro_file_seen:
        for report_id, entries in drug_by_report.items():
            if report_id in used_drug_reports:
                continue
            meta = drug_report_meta.get(report_id, {})
            if meta.get("pid") != target_id:
                continue
            date_text = meta.get("date", "")
            for entry in entries:
                if " " not in entry:
                    continue
                drug, result = entry.rsplit(" ", 1)
                add_lab_metric(date_text, "药敏检验报告", report_id, drug, result)

    for (date_text, project, _report_id), metrics in sorted(lab_groups.items()):
        if metrics:
            append_record(
                {
                    "来源": "检验报告",
                    "时间": date_text,
                    "检验项目": project,
                    "指标数据": metrics,
                }
            )

    # 最后统一排序，让左侧时间线和 ScopeRAG 的输入稳定可复现。
    rank = {"入院记录": 0, "首次病程录": 1, "查房记录": 2, "检查报告": 3, "检验报告": 4}
    data_content.sort(
        key=lambda item: (
            item.get("记录时间") or item.get("时间") or "9999-99-99",
            rank.get(item.get("来源", ""), 9),
        )
    )
    return data_content


def split_display_and_agent_content(data_content: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """把“预处理展示资料”和“实际进入 Agent 的资料”分开。

    demo 需要给评审看到完整预处理结果，所以入院记录可以出现在左侧时间线；
    但 Agent 输入要遵守核心工作流的语义：
    - 出院小结永远不作为生成证据，只能用于盲审；
    - 如果已有首次病程录，入院记录只做展示和兜底说明，不进入 Agent；
    - 如果没有首次病程录，入院记录才作为 Agent1 档案域的 fallback。
    """

    has_first_course = any("首次病程录" in str(item.get("来源", "")) for item in data_content)
    display_content: List[Dict[str, Any]] = []
    agent_content: List[Dict[str, Any]] = []

    for item in data_content:
        source = str(item.get("来源", ""))
        display_item = dict(item)
        include_for_agent = True
        role_text = "进入 Agent"
        role_key = "accepted"

        if "出院小结" in source:
            include_for_agent = False
            role_text = "仅盲审，不进 Agent"
            role_key = "metadata"
        elif has_first_course and "入院记录" in source:
            include_for_agent = False
            role_text = "仅预处理展示；首次缺失时才输入"
            role_key = "metadata"

        display_item["_used_for_agent"] = include_for_agent
        display_item["_input_role"] = role_text
        display_item["_input_role_key"] = role_key
        display_content.append(display_item)
        if include_for_agent:
            agent_content.append(item)

    return display_content, agent_content


def serialize_record(item: Dict[str, Any]) -> str:
    """把一条结构化 ``数据内容`` 记录转成可读证据全文。

    LocalEvidenceStore 和左侧时间线都需要展示统一文本；检验/检查记录本来是
    dict 结构，这里转成“日期、项目、结论/指标”的证据块。
    """

    source = item.get("来源", "")
    # 检验报告保留所有指标键值，尤其是带箭头或异常标记的项目。
    if "检验报告" in source:
        metrics = item.get("指标数据", {})
        if isinstance(metrics, dict):
            metric_text = "，".join(f"{key}:{value}" for key, value in metrics.items())
        else:
            metric_text = str(metrics)
        return f"日期：{item.get('时间', '')}\n检验项目：{item.get('检验项目', '')}\n指标数据：{metric_text}"
    # 检查报告只保留项目和结论，避免把它混入 Agent4 的化验指标语境。
    if "检查报告" in source:
        return (
            f"日期：{item.get('时间', '')}\n"
            f"检查项目：{item.get('检查项目', '')}\n"
            f"部位：{item.get('部位', '')}\n"
            f"检查所见：{item.get('检查所见', '')}\n"
            f"检查结论：{item.get('检查结论', '')}"
        )
    return str(item.get("内容", ""))


def split_chunks(text: str, size: int = 680, overlap: int = 100) -> List[str]:
    """把长证据切成带重叠的 chunk，供本地检索使用。

    0604 批处理版从 MySQL 里的 patient_evidence_chunks 读取 chunk；
    网页 demo 上传的是临时 Excel，没有预建向量库，所以这里临时切块。
    overlap 用来减少关键信息刚好落在切分边界时被截断的问题。
    """

    text = normalize_text_for_compare(text)
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def feature_set(text: str) -> set:
    """把文本转成简易可匹配特征集合。

    交互 demo 为了不强依赖 MySQL 向量库，使用字符 n-gram、英文/数字 token
    和日期 token 做轻量检索。它不是论文中的最终向量检索实现，只是网页上传
    场景下的本地证据适配层。
    """

    text = str(text or "").lower()
    latin = re.findall(r"[a-z0-9][a-z0-9_.%+-]*", text)
    dates = re.findall(r"\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}", text)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = ["".join(chinese_chars[i : i + 2]) for i in range(max(0, len(chinese_chars) - 1))]
    trigrams = ["".join(chinese_chars[i : i + 3]) for i in range(max(0, len(chinese_chars) - 2))]
    return set(latin + dates + bigrams + trigrams)


class LocalEvidenceStore:
    """单次上传文件的临时检索库。

    0615 的正式批处理流程依赖 ``VectorDatabase`` 从 MySQL 读取预计算向量；
    demo paper 的网页更适合“上传一个病例马上看交互解释”。因此本类模拟
    VectorDatabase.search 的返回结构，让后续 ``core.format_evidence_package``
    和 Agent 投票逻辑无需改动。
    """

    def __init__(self, data_content: List[Dict[str, Any]], patient_id: str):
        """把数据内容切块，并为每个 chunk 预先计算检索特征。"""

        self.patient_id = patient_id
        self.rows: List[Dict[str, Any]] = []
        for source_idx, item in enumerate(data_content, start=1):
            source = item.get("来源", "病历资料")
            record_time = item.get("记录时间") or item.get("时间") or ""
            full_text = serialize_record(item)
            title = f"{record_time} {source}".strip()
            for chunk_idx, chunk in enumerate(split_chunks(full_text)):
                # 字段名尽量贴近 0604 MySQL 检索返回值，保证 merge_hits_by_source_record
                # 和 format_evidence_package 可以直接复用。
                self.rows.append(
                    {
                        "chunk_id": f"local-{source_idx}-{chunk_idx}",
                        "patient_id": patient_id,
                        "source_record_id": f"local-{source_idx}",
                        "source_name": source,
                        "source_type": source,
                        "record_time": record_time,
                        "anchor_date": record_time,
                        "chunk_type": source,
                        "chunk_index": chunk_idx,
                        "chunk_text": chunk,
                        "title": title,
                        "full_text": full_text,
                        "content": chunk,
                        "_features": feature_set(f"{title}\n{chunk}"),
                    }
                )

    def search(
        self,
        query: str,
        top_k: int = 4,
        kg_filter_entities: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """按 query 与 chunk 特征重合度返回证据命中。

        返回值仿照 ``VectorDatabase.search``：每条记录包含 chunk_text、
        full_text、source_name、record_time、score 等字段。这样 Agent 的
        证据包格式在正式批处理和网页 demo 中保持一致。
        """

        query_features = feature_set(query)
        query_text = str(query or "").strip().lower()
        kg_filter_set = set(kg_filter_entities or [])
        scored: List[Tuple[float, Dict[str, Any]]] = []
        candidate_rows = self.rows
        if kg_filter_set:
            kg_rows = [
                row
                for row in self.rows
                if kg_adapter.text_mentions_any_entity(
                    f"{row.get('title', '')}\n{row.get('chunk_text', '')}\n{row.get('full_text', '')}",
                    kg_filter_set,
                )
            ]
            if kg_rows:
                candidate_rows = kg_rows

        for row in candidate_rows:
            # 使用特征交集作为粗略相关性，同时用 sqrt(length) 做长度归一化，
            # 避免很长的证据块天然拿到过高分。
            features = row.get("_features", set())
            overlap = len(query_features & features)
            score = overlap / math.sqrt(len(features) + 1)
            # 如果完整 query 字符串直接出现在证据中，额外加分。
            blob = f"{row.get('title', '')}\n{row.get('chunk_text', '')}".lower()
            if query_text and query_text in blob:
                score += 2.0
            if score <= 0 and query_features:
                continue
            clean_row = {k: v for k, v in row.items() if k != "_features"}
            clean_row["score"] = round(float(score), 4)
            clean_row["kg_filter_entities"] = sorted(kg_filter_set)
            clean_row["kg_filtered_pool"] = bool(kg_filter_set)
            scored.append((score, clean_row))

        scored.sort(key=lambda item: (item[0], item[1].get("record_time", "")), reverse=True)
        # 这里不再做“无命中就返回前几条”的兜底。demo 需要清楚区分
        # “确实检索过但没有命中”和“返回了相关证据”，否则前端会像用户指出的
        # 那样显得好像系统检索到了证据但又说不清来源。
        return [row for _, row in scored[:top_k]]


def build_timeline(data_content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """构造左侧“病历证据时间线”的前端数据。

    每条 timeline item 都包含日期、来源、短预览和可展开原文；这部分不参与
    Agent 决策，只服务 demo paper 强调的 evidence exploration。
    """

    timeline = []
    for idx, item in enumerate(data_content, start=1):
        source = item.get("来源", "病历资料")
        date = item.get("记录时间") or item.get("时间") or ""
        content = serialize_record(item)
        timeline.append(
            {
                "id": f"e{idx}",
                "date": date or "未标注日期",
                "source": source,
                "title": f"{date} {source}".strip(),
                "preview": preview_text(content, 180),
                "content": content,
                "used_for_agent": item.get("_used_for_agent", True),
                "input_role": item.get("_input_role", "进入 Agent"),
                "input_role_key": item.get("_input_role_key", "accepted"),
            }
        )
    return sorted(timeline, key=lambda item: item.get("date") or "9999")


def _elapsed_seconds(started_at: float) -> float:
    return round(max(0.0, time.time() - started_at), 3)


def _compact_package_for_0615_trace(package: Dict[str, Any], max_records: int = 4) -> List[Dict[str, Any]]:
    records = []
    for record in package.get("packages", [])[:max_records]:
        chunks = []
        for chunk in (record.get("matched_chunks", []) or [])[:3]:
            chunks.append(
                {
                    "score": chunk.get("score", 0.0),
                    "chunk_type": chunk.get("chunk_type", ""),
                    "date": chunk.get("anchor_date") or chunk.get("record_time", ""),
                    "text": preview_text(chunk.get("chunk_text", ""), 900),
                }
            )
        records.append(
            {
                "source_name": record.get("source_name", ""),
                "source_type": record.get("source_type", ""),
                "record_time": record.get("record_time", ""),
                "title": record.get("title", ""),
                "source_record_id": record.get("source_record_id", ""),
                "best_score": record.get("best_score", 0.0),
                "all_dates": record.get("all_dates", []),
                "matched_chunks": chunks,
                "full_text_preview": preview_text(record.get("full_text", ""), 900),
            }
        )
    return records


def summarize_0615_trace(trace: Dict[str, Any]) -> Dict[str, int]:
    if hasattr(core, "_summarize_trace_counts"):
        return core._summarize_trace_counts(trace)

    rounds = trace.get("rounds", []) if isinstance(trace, dict) else []
    counts = {
        "rounds_executed": 0,
        "accepted_reject_count": 0,
        "filtered_reject_count": 0,
        "patch_count": 0,
        "applied_patch_count": 0,
    }
    for round_item in rounds if isinstance(rounds, list) else []:
        if not isinstance(round_item, dict):
            continue
        if round_item.get("agent_votes") or round_item.get("judge"):
            counts["rounds_executed"] += 1
        counts["accepted_reject_count"] += len(round_item.get("accepted_rejects", []) or [])
        counts["filtered_reject_count"] += len(round_item.get("filtered_rejects", []) or [])
        judge = round_item.get("judge", {}) or {}
        counts["patch_count"] += int(judge.get("patch_count") or 0)
        counts["applied_patch_count"] += int(judge.get("applied_count") or 0)
    return counts


def _patch_trace_from_0615_round(
    state: core.PatientGraphState,
    updates: Dict[str, Any],
    round_idx: int,
) -> Dict[str, Any]:
    trace = updates.get("trace") or state.get("trace") or {}
    rounds = trace.get("rounds", []) if isinstance(trace, dict) else []
    round_trace = rounds[round_idx] if isinstance(rounds, list) and len(rounds) > round_idx else {}
    judge = round_trace.get("judge", {}) if isinstance(round_trace, dict) else {}
    patches = judge.get("patches", []) or []
    diff = judge.get("diff", []) or []

    changed_fields = []
    for item in diff:
        field_long = item.get("field", "")
        field_short = core.LONG_TO_SHORT_FIELD.get(field_long, field_long)
        patch = next((patch for patch in patches if patch.get("field") == field_short), {})
        changed_fields.append(
            {
                "field": field_short,
                "field_long": field_long,
                "before": item.get("before", ""),
                "after": item.get("after", ""),
                "patch": patch,
            }
        )

    evidence_text = "\n\n".join(
        (
            f"[Agent: {item['agent']} | field: {item['field']}]\n"
            f"{item['retrieved_evidence']}"
        )
        for item in state.get("objection_evidences", [])
    )

    return {
        "round": round_idx + 1,
        "patches": patches,
        "patch_count": int(judge.get("patch_count") or 0),
        "applied_count": int(judge.get("applied_count") or 0),
        "changed_fields": changed_fields,
        "evidence": evidence_text,
        "elapsed_seconds": judge.get("elapsed_seconds", 0),
        "final_status": updates.get("final_status", state.get("final_status", "")),
        "accepted_rejects": round_trace.get("accepted_rejects", []) if isinstance(round_trace, dict) else [],
        "filtered_rejects": round_trace.get("filtered_rejects", []) if isinstance(round_trace, dict) else [],
    }


# Backward-compatible aliases for local scripts/tests that still use the old
# helper names after the 0615 core switch.
_compact_package_for_0604_trace = _compact_package_for_0615_trace
summarize_0604_trace = summarize_0615_trace
_patch_trace_from_0604_round = _patch_trace_from_0615_round


def demo_retrieve_evidence_node(state: core.PatientGraphState) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """网页 demo 版证据检索节点。

    与 ``core.patient_retrieve_evidence_node`` 的区别：
    - 不访问 MySQL；
    - 使用 LocalEvidenceStore 从本次上传的四份 Excel 构建临时证据库；
    - 仍然复用核心工作流的 ``_make_search_queries`` 和 ``format_evidence_package``；
    - 额外返回 ``trace``，用于前端右栏展示 query、命中证据和最晚证据日期。
    """

    local_store = LocalEvidenceStore(state["data_content"], state["patient_id"])
    evidence_dict: Dict[str, str] = {}
    evidence_pkg_dict: Dict[str, Any] = {}
    trace: Dict[str, Any] = {}
    core_trace = state.get("trace", {})
    retrieval_trace = core_trace.setdefault("retrieval", {})

    for agent_name, content_snippet in state["agent_tasks"].items():
        agent_started = time.time()
        # 每个 Agent 根据自己负责的字段生成检索词，保证解释面板能回答
        # “证据来自哪里、检索时问了什么”。
        base_queries = core._make_search_queries(state["llm"], agent_name, content_snippet)
        queries = kg_adapter.expand_queries(base_queries)
        raw_hits: List[Dict[str, Any]] = []
        query_trace = []
        for query in queries:
            query_started = time.time()
            kg_filter_entities = kg_adapter.related_entities_for_query(query)
            graph_trace = neo4j_kg_rag.related_record_ids(state["patient_id"], query)
            graph_record_ids = graph_trace.get("record_ids", []) if graph_trace.get("enabled") else []
            hits_before_rerank = local_store.search(
                query,
                top_k=8,
                kg_filter_entities=kg_filter_entities,
            )
            hits = kg_adapter.rerank_hits(query, hits_before_rerank)
            hits = neo4j_kg_rag.boost_hits_with_graph_records(hits, graph_record_ids)[:4]
            raw_hits.extend(hits)
            query_trace.append(
                {
                    "query": query,
                    "hit_count": len(hits),
                    "kg_expanded": query not in base_queries,
                    "kg_filter_entities": sorted(kg_filter_entities),
                    "kg_filter_enabled": bool(kg_filter_entities),
                    "graph_rag_enabled": bool(graph_trace.get("enabled")),
                    "graph_rag_reason": graph_trace.get("reason", ""),
                    "graph_query_entities": graph_trace.get("query_entities", []),
                    "graph_record_ids": graph_record_ids,
                    "graph_records": graph_trace.get("records", []),
                    "elapsed_seconds": _elapsed_seconds(query_started),
                }
            )
        package = core.format_evidence_package(agent_name, queries, raw_hits)
        evidence_dict[agent_name] = package.get("formatted_text", "")
        evidence_pkg_dict[agent_name] = package
        trace[agent_name] = {
            "agent": agent_name,
            "label": AGENT_LABELS.get(agent_name, agent_name),
            "category": AGENT_MODULES.get(agent_name, {}).get("category", ""),
            "category_key": AGENT_MODULES.get(agent_name, {}).get("category_key", ""),
            "searched": True,
            "queries": queries,
            "base_queries": base_queries,
            # core.format_evidence_package 返回的结构化证据 key 是 packages。
            # 旧版这里误读 grouped_records，导致前端明明有命中却显示“没有检索命中”。
            "records": package.get("packages", []),
            "latest_evidence_date": package.get("latest_evidence_date", ""),
            "formatted_text": package.get("formatted_text", ""),
        }
        retrieval_trace[agent_name] = {
            "content_snippet_preview": preview_text(content_snippet, 1200),
            "queries": queries,
            "base_queries": base_queries,
            "query_trace": query_trace,
            "top_evidence": _compact_package_for_0615_trace(package),
            "latest_evidence_date": package.get("latest_evidence_date", ""),
            "elapsed_seconds": _elapsed_seconds(agent_started),
        }

    return {"evidence_dict": evidence_dict, "evidence_pkg_dict": evidence_pkg_dict, "trace": core_trace}, trace


def demo_judge_node(state: core.PatientGraphState) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """网页 demo 版 Judge 节点。

    这里直接复用 0615 的 ``patient_judge_node``，再从 0615 trace 中反推
    前端需要的 patch trace，避免 Web demo 维护一份分叉 Judge 逻辑。
    """

    round_idx = int(state["round_idx"])
    updates = core.patient_judge_node(state)
    return updates, _patch_trace_from_0615_round(state, updates, round_idx)


def vote_trace(state: core.PatientGraphState) -> List[Dict[str, Any]]:
    """把本轮 Agent 原始投票输出整理成前端可渲染的审计行。

    Agent vote 返回的是 ``(raw_text, agent_name)``；这里使用核心工作流的
    ``safe_parse_vote_json`` 提取 decision、field、reason、evidence_quote，
    同时保留 raw 文本，方便前端 details 展示原始 JSON。
    """

    rows = []
    for raw_text, agent_name in state.get("current_votes", []):
        parsed = core.safe_parse_vote_json(raw_text)
        rows.append(
            {
                "round": int(state.get("round_idx", 0)) + 1,
                "agent": agent_name,
                "label": AGENT_LABELS.get(agent_name, agent_name),
                "category": AGENT_MODULES.get(agent_name, {}).get("category", ""),
                "category_key": AGENT_MODULES.get(agent_name, {}).get("category_key", ""),
                "raw": raw_text,
                "parsed": parsed,
                "decision": parsed.get("decision", "approve"),
                "field": parsed.get("field", ""),
                "reason": parsed.get("reason", ""),
                "evidence_quote": parsed.get("evidence_quote", ""),
            }
        )
    return rows


def build_field_explanations(
    summary: Dict[str, Any],
    evidence_trace: Dict[str, Any],
    vote_history: List[Dict[str, Any]],
    objection_history: List[Dict[str, Any]],
    patch_history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """为终稿中每个字段生成“为什么这么写”的解释对象。

    前端点击字段时需要一次性看到：
    - 该字段由哪些 Agent 负责；
    - 相关检索证据来自哪里；
    - 哪些 Agent 反对过；
    - Judge 是否对该字段应用 patch；
    - 当前字段属于“档案/诊疗经过/特殊检查/检验结果”哪一类，以及质控状态。

    这个函数把 vote/evidence/patch 三类运行轨迹按字段聚合，形成右侧
    字段解释面板的数据源。
    """

    explanations: Dict[str, Any] = {}
    ordered_fields = [field for field in FIELD_ORDER if field in summary]
    ordered_fields.extend(field for field in summary if field not in ordered_fields)

    for field in ordered_fields:
        short_key = core.LONG_TO_SHORT_FIELD.get(field, "")
        module = FIELD_MODULES.get(field, {"agent": "", "category": "初稿", "category_key": "metadata"})
        agents = [module["agent"]] if module.get("agent") else []
        category = module.get("category", "初稿")
        category_key = module.get("category_key", "metadata")
        related_evidence = []
        # 只取每个责任 Agent 的前几条命中，既保留证据可追溯性，也避免
        # 字段解释面板过长。
        for agent_name in agents:
            agent_trace = evidence_trace.get(agent_name, {})
            for record in agent_trace.get("records", [])[:4]:
                matched_chunks = record.get("matched_chunks", []) or []
                chunk_preview = matched_chunks[0].get("chunk_text", "") if matched_chunks else ""
                related_evidence.append(
                    {
                        "agent": agent_name,
                        "label": AGENT_LABELS.get(agent_name, agent_name),
                        "source": record.get("source_name", ""),
                        "source_type": record.get("source_type", ""),
                        "source_record_id": record.get("source_record_id", ""),
                        "date": record.get("record_time", ""),
                        "score": record.get("best_score", ""),
                        "preview": preview_text(record.get("full_text") or chunk_preview),
                        "content": record.get("full_text") or chunk_preview,
                        "matched_chunks": matched_chunks[:3],
                    }
                )

        if related_evidence:
            evidence_coverage = {
                "status": "has_evidence",
                "label": "有候选病历片段",
                "record_count": len(related_evidence),
            }
        elif category_key == "archive":
            evidence_coverage = {
                "status": "structured_extraction",
                "label": "仅结构化抽取或模板拼接",
                "record_count": 0,
            }
        elif category_key == "metadata":
            evidence_coverage = {
                "status": "template_only",
                "label": "仅模板拼接",
                "record_count": 0,
            }
        else:
            evidence_coverage = {
                "status": "no_hit",
                "label": "无检索命中",
                "record_count": 0,
            }

        # related_votes 包含同字段的直接投票，也包含责任 Agent 对自己字段组
        # 的投票，帮助用户看到“哪个 Agent 审过这一块”。
        related_votes = [
            item
            for item in vote_history
            if item.get("field") == short_key or item.get("agent") in agents
        ]
        direct_objections = [
            item
            for item in objection_history
            if item.get("field") == short_key
        ]
        related_patches = []
        for patch_round in patch_history:
            for changed in patch_round.get("changed_fields", []):
                if changed.get("field") == short_key or changed.get("field_long") == field:
                    related_patches.append({**changed, "round": patch_round.get("round")})

        # 这里保留质控状态，但前端字段 badge 主要显示四类模块：
        # 档案、诊疗经过、特殊检查、检验结果。这样能更直观体现 Agent1-4 分工。
        if related_patches:
            why = f"该字段属于{category}模块，由责任 Agent 生成；随后 Judge 根据有效反对意见应用了局部 patch。"
            status = "revised"
            status_text = "Judge 已修订"
        elif direct_objections:
            why = f"该字段属于{category}模块，曾被 Agent 反对；但反对意见未形成可应用 patch，终稿保留当前写法。"
            status = "challenged"
            status_text = "有反对意见，未修订"
        elif short_key in VOTED_FIELDS:
            why = f"该字段属于{category}模块，由责任 Agent 生成，并经过本轮投票核查；本次未触发 Judge patch。"
            status = "reviewed"
            status_text = "已投票核查"
        else:
            why = f"该字段属于{category}模块，由责任 Agent 抽取或模板拼接；作为稳定结构化字段，随初稿组装完成一致性校验。"
            status = "extracted"
            status_text = "已抽取校验"

        explanations[field] = {
            "field": field,
            "short_key": short_key,
            "value": summary.get(field, ""),
            "agents": [{"name": name, "label": AGENT_LABELS.get(name, name)} for name in agents],
            "category": category,
            "category_key": category_key,
            "why": why,
            "status": status,
            "status_text": status_text,
            "evidence_coverage": evidence_coverage,
            "evidence": related_evidence,
            "votes": related_votes,
            "objections": direct_objections,
            "patches": related_patches,
        }

    return explanations


def _parse_summary_date(value: Any) -> Optional[datetime]:
    """只接受 YYYY-MM-DD，避免把含糊日期误判为可比较日期。"""

    text = normalize_text_for_compare(value)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        return None


def build_quality_checks(summary: Dict[str, Any], data_content: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """生成确定性质控线索，不修改出院小结内容。

    这里只检查结构化问题：必填字段、空值、日期格式/顺序和明显 Excel 残留。
    不评价中文表述是否合适，也不做医学诊断判断。
    """

    items: List[Dict[str, Any]] = []
    seen_missing = set()

    def add_item(severity: str, check_type: str, field: str, message: str, value: Any = "") -> None:
        items.append(
            {
                "severity": severity,
                "type": check_type,
                "field": field,
                "message": message,
                "value_preview": preview_text(normalize_text_for_compare(value), 180),
            }
        )

    for field in REQUIRED_QC_FIELDS:
        if field not in summary:
            seen_missing.add(field)
            add_item("error", "missing_field", field, "必填字段缺失。")
            continue
        value = normalize_text_for_compare(summary.get(field, ""))
        if not value:
            add_item("warning", "empty_field", field, "字段为空，建议医生复核是否需要补充。")

    for field in [core.ADM_DATE, core.DIS_DATE]:
        if field in seen_missing:
            continue
        value = normalize_text_for_compare(summary.get(field, ""))
        if value and _parse_summary_date(value) is None:
            add_item("warning", "date_format", field, "日期格式不是 YYYY-MM-DD，建议复核。", value)

    adm_date = _parse_summary_date(summary.get(core.ADM_DATE, ""))
    dis_date = _parse_summary_date(summary.get(core.DIS_DATE, ""))
    if adm_date and dis_date and dis_date < adm_date:
        add_item(
            "error",
            "date_order",
            core.DIS_DATE,
            "出院时间早于入院时间，建议复核日期或患者材料是否匹配。",
            summary.get(core.DIS_DATE, ""),
        )

    residue_pattern = re.compile(r"_x[0-9A-Fa-f]{4}_|[?？]r|�")
    for field, raw_value in summary.items():
        value = str(raw_value or "")
        if residue_pattern.search(value):
            add_item("warning", "excel_residue", field, "字段中仍存在明显 Excel/Word 导出残留符号。", value)
        normalized = normalize_text_for_compare(value).strip().lower()
        if normalized in {"nan", "none", "null"}:
            add_item("warning", "placeholder_value", field, "字段值疑似占位空值，建议复核。", value)

    if data_content:
        items.extend(kg_adapter.check_summary_consistency(summary, data_content))

    return {
        "items": items,
        "issue_count": len(items),
        "error_count": sum(1 for item in items if item["severity"] == "error"),
        "warning_count": sum(1 for item in items if item["severity"] == "warning"),
    }


def sanitize_summary_values(summary: Dict[str, Any]) -> Dict[str, Any]:
    """清理 summary 字段值中的导出残留符号。

    这里不做医学内容改写，只把 ``?r/？r/_x000D_`` 等版式残留恢复成换行，
    防止终稿展示和后续投票中出现“1.xxx?r2.xxx”。
    """

    return {key: normalize_text_for_compare(value) for key, value in summary.items()}


def format_summary_text(summary: Dict[str, Any]) -> str:
    """把 summary dict 格式化成盲审和复制按钮使用的纯文本。"""

    lines = []
    ordered_fields = [field for field in FIELD_ORDER if field in summary]
    ordered_fields.extend(field for field in summary if field not in ordered_fields)
    for field in ordered_fields:
        value = normalize_text_for_compare(summary.get(field, ""))
        lines.append(f"【{field}】\n{value}")
    return "\n\n".join(lines).strip()


def read_excel_bytes(raw: bytes) -> pd.DataFrame:
    """从 Excel 字节读取所有 sheet，并合并成一个 DataFrame。

    根目录预处理脚本用 openpyxl 逐 sheet 流式读取；demo 这里为了少引入
    额外依赖，使用 pandas 一次读出所有 sheet。合并后仍按列位置读取，
    能兼容“检验报告.xlsx”这种多 sheet 文件。
    """

    sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, dtype=str)
    if isinstance(sheets, dict):
        frames = [frame for frame in sheets.values() if frame is not None and not frame.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True, sort=False)
    return sheets


async def read_excel_upload(upload: UploadFile) -> pd.DataFrame:
    """异步读取上传 Excel。

    pandas.read_excel 是阻塞 I/O/CPU 操作，放到线程里执行可以避免卡住
    FastAPI 的事件循环，尤其是用户上传较大的 xlsx 时。
    """

    raw = await upload.read()
    return await asyncio.to_thread(read_excel_bytes, raw)


async def read_excel_sources(uploads: List[UploadFile]) -> List[ExcelSource]:
    """读取同一类别下的一组 Excel，并保留文件名。

    目录上传会把“检查报告”拆成多个文件；前端会按类别传多份文件，后端
    在这里统一变成 ``(filename, DataFrame)``，供 build_data_content 判断列布局。
    """

    sources: List[ExcelSource] = []
    for upload in uploads:
        df = await read_excel_upload(upload)
        sources.append((upload.filename or "uploaded.xlsx", df))
    return sources


def merge_uploads(single: Optional[UploadFile], many: Optional[List[UploadFile]]) -> List[UploadFile]:
    """合并旧版单文件字段和新版目录多文件字段。

    这样原来的四个手动上传控件还能用；目录上传则通过 ``files_adm``、
    ``files_round`` 等多文件字段进入同一条处理链。
    """

    uploads: List[UploadFile] = []
    if many:
        uploads.extend([item for item in many if item is not None])
    if single is not None:
        uploads.append(single)
    return uploads


def select_primary_admission_upload(uploads: List[UploadFile]) -> List[UploadFile]:
    """选择“首次病程录/入院记录”上传文件。

    demo 需要在预处理时间线里展示入院记录，以便说明“首次病程录缺失时
    会用什么材料兜底”。因此目录里两者都存在时会都读取；真正进入 Agent
    前再由 split_display_and_agent_content 决定是否过滤入院记录。
    """

    def name_of(upload: UploadFile) -> str:
        return (upload.filename or "").lower()

    first_course = [upload for upload in uploads if "首次病程" in name_of(upload)]
    admission = [upload for upload in uploads if "入院记录" in name_of(upload)]
    if first_course:
        return first_course[:1] + admission[:1]
    if admission:
        return admission[:1]
    # 手动上传时文件名可能被改过；仍只取一个，避免这一类材料重复进入链路。
    return uploads[:1]


def select_preferred_exam_uploads(uploads: List[UploadFile]) -> List[UploadFile]:
    """检查报告优先使用补充文件中的三张新表。

    单病人目录里可能同时有旧版 ``检查报告.xlsx`` 和新补充的
    ``放射报告/心电肺功能报告/超声内镜病理报告``。后者列结构更完整，
    因此一旦存在新表，就忽略旧版宽表。
    """

    preferred_keywords = ["放射", "心电", "肺功能", "超声", "内镜", "病理"]
    preferred = [
        upload
        for upload in uploads
        if any(keyword in (upload.filename or "") for keyword in preferred_keywords)
    ]
    return preferred or uploads


def select_preferred_lab_uploads(uploads: List[UploadFile]) -> List[UploadFile]:
    """检验报告优先使用补充检验、微生物和药敏文件。

    如果目录中存在 ``检验报告_补充.xlsx``、``微生物.xlsx`` 或
    ``药敏结果.xlsx``，则旧版 ``检验报告.xlsx`` 不再进入 demo 管线。
    """

    preferred_keywords = ["检验报告_补充", "微生物", "药敏"]
    preferred = [
        upload
        for upload in uploads
        if any(keyword in (upload.filename or "") for keyword in preferred_keywords)
    ]
    return preferred or uploads


async def run_demo_stream(
    adm_uploads: List[UploadFile],
    round_uploads: List[UploadFile],
    exam_uploads: List[UploadFile],
    lab_uploads: List[UploadFile],
    max_loops: int,
):
    """运行完整的单病人交互式 demo，并持续向前端推送 SSE 事件。

    这是网页 demo 的主流程。它复用 0615 patient_graph 的 state、节点契约、
    路由条件、Agent 投票和 Judge patch 规则，但没有直接调用
    ``core.get_patient_graph_app().invoke()``：
    prepare -> generate_draft -> build_summary -> retrieve_evidence(demo版)
    -> vote/evaluate/judge 循环。

    原因是正式 patient_graph 的 retrieve_evidence 节点依赖 MySQL 向量库，
    而网页 demo 面对的是用户临时上传的 Excel，需要用 LocalEvidenceStore
    替换为本地临时证据检索；同时将关键状态转换为 SSE 事件供前端审计面板使用。
    """

    # 这些 history 会在运行过程中累积，最终被 build_field_explanations
    # 聚合成字段级解释。
    started_at = time.time()
    vote_history: List[Dict[str, Any]] = []
    objection_history: List[Dict[str, Any]] = []
    patch_history: List[Dict[str, Any]] = []
    evidence_trace: Dict[str, Any] = {}
    state: Dict[str, Any] = {}

    try:
        if not getattr(core, "API_KEYS", None):
            yield sse(
                {
                    "event": "error",
                    "step": "config",
                    "message": "未配置 LLM API key。请在启动 demo_app.py 的同一个终端设置 SILICONFLOW_API_KEYS 或 BISHE_API_KEYS，然后重启服务。",
                }
            )
            return

        # 阶段 1：读取和校验上传文件。demo 强制单病人，以保证证据链干净。
        yield sse({"event": "status", "step": "upload", "status": "running", "message": "正在读取病例目录/Excel 文件。"})
        adm_sources, round_sources, exam_sources, lab_sources = await asyncio.gather(
            read_excel_sources(adm_uploads),
            read_excel_sources(round_uploads),
            read_excel_sources(exam_uploads),
            read_excel_sources(lab_uploads),
        )

        patient_ids = collect_patient_ids_from_sources(adm_sources + round_sources)
        if len(patient_ids) != 1:
            yield sse(
                {
                    "event": "error",
                    "step": "upload",
                    "message": f"检测到 {len(patient_ids)} 个病人 ID，请上传同一位患者的材料，或使用只包含单病人的目录。",
                    "patient_ids": patient_ids[:12],
                }
            )
            return

        patient_id = patient_ids[0]
        data_content = await asyncio.to_thread(
            build_data_content,
            adm_sources,
            round_sources,
            exam_sources,
            lab_sources,
            patient_id,
        )
        if not data_content:
            yield sse({"event": "error", "step": "upload", "message": "文件已读取，但没有抽取到有效病历内容。"})
            return

        display_content, agent_data_content = split_display_and_agent_content(data_content)
        if not agent_data_content:
            yield sse({"event": "error", "step": "upload", "message": "预处理成功，但过滤出院小结/备用材料后没有可进入 Agent 的证据。"})
            return
        kg_trace = kg_adapter.build_case_graph(agent_data_content)

        # timeline 是纯 UI 数据，先推给左栏，让用户能在长时间 LLM 调用前
        # 看到病例已经解析成功。
        timeline = build_timeline(display_content)
        yield sse(
            {
                "event": "timeline",
                "step": "upload",
                "status": "success",
                "message": f"病例 {patient_id} 已载入，预处理 {len(display_content)} 条资料，其中 {len(agent_data_content)} 条进入 Agent。",
                "patient_id": patient_id,
                "timeline": timeline,
                "kg_trace": kg_trace,
            }
        )

        # 初始化 0615 PatientGraphState。db_conn 置 None，因为 demo 检索节点
        # 使用本地上传文件，不访问 MySQL VectorDatabase。
        max_loops_clamped = max(1, min(int(max_loops or 3), 5))
        patient_record = {core.DATA_CONTENT: agent_data_content, "ID": patient_id}
        state = {
            "patient_id": patient_id,
            "patient_record": patient_record,
            "db_conn": None,
            "max_loops": max_loops_clamped,
            "trace": core.init_patient_trace(patient_id, patient_record, max_loops_clamped),
        }

        # 阶段 2：prepare 节点。此处完全复用 0615 最新工作流的 ScopeRAGEngine 初始化、
        # 档案域、病程域、检查检验域三类材料切分逻辑。
        yield sse({"event": "status", "step": "prepare", "status": "running", "message": "LangGraph prepare 节点正在切分档案域、病程域和检查检验域。"})
        updates = await asyncio.to_thread(core.patient_prepare_node, state)
        state.update(updates)
        yield sse(
            {
                "event": "scope",
                "step": "prepare",
                "status": "success",
                "message": "RAG 三类材料域已准备。",
                "scope": {
                    "archive": preview_text(state.get("header_src", ""), 520),
                    "round_count": len(state.get("ward_round_list", [])),
                    "exam_preview": preview_text(state.get("exam_src", ""), 520),
                    "lab_dates": sorted(list(state.get("lab_db_dict", {}).keys()))[:12],
                },
            }
        )

        # 阶段 3：并行生成初稿。核心工作流节点内部会并行跑 Agent1-4；这里在节点
        # 完成后，把四个 Agent 的产物分别推给前端审计面板。
        yield sse({"event": "status", "step": "generate_draft", "status": "running", "message": "Agent1-4 正在并行生成出院小结初稿。"})
        updates = await asyncio.to_thread(core.patient_generate_draft_node, state)
        state.update(updates)
        for agent_name, payload_key in [
            ("Agent1", "admin_data"),
            ("Agent2", "course_text"),
            ("Agent3", "exam_text"),
            ("Agent4", "lab_text"),
        ]:
            yield sse(
                {
                    "event": "agent",
                    "step": "generate_draft",
                    "status": "success",
                    "agent": agent_name,
                    "label": AGENT_LABELS.get(agent_name, agent_name),
                    "data": state.get(payload_key, {}),
                }
            )

        # 阶段 4：组装标准出院小结字段。
        updates = await asyncio.to_thread(core.patient_build_summary_node, state)
        state.update(updates)
        state["current_summary"] = sanitize_summary_values(state.get("current_summary", {}))
        yield sse(
            {
                "event": "summary",
                "step": "build_summary",
                "status": "draft",
                "message": "初稿已组装，进入检索和投票。",
                "summary": state.get("current_summary", {}),
                "summary_text": format_summary_text(state.get("current_summary", {})),
            }
        )

        # 阶段 5：检索证据。这里调用 demo 版检索节点，原因是网页上传的病例
        # 不一定已经进入 MySQL 向量库；但检索包格式仍和 0604 保持一致。
        yield sse({"event": "status", "step": "retrieve_evidence", "status": "running", "message": "正在为每个 Agent 生成检索词并拉取证据。"})
        updates, evidence_trace = await asyncio.to_thread(demo_retrieve_evidence_node, state)
        state.update(updates)
        yield sse(
            {
                "event": "evidence",
                "step": "retrieve_evidence",
                "status": "success",
                "message": "Agent 证据包已生成。",
                "evidence": evidence_trace,
            }
        )

        # 阶段 6：多轮 vote/evaluate/judge 闭环。每一轮都推送：
        # - votes：Agent 原始投票和解析结果；
        # - objections：程序侧过滤后真正有效的反对意见；
        # - patches：Judge 生成并应用的局部修订。
        while True:
            current_round = int(state.get("round_idx", 0)) + 1
            yield sse(
                {
                    "event": "status",
                    "step": "vote",
                    "status": "running",
                    "round": current_round,
                    "message": f"第 {current_round} 轮 Agent 投票开始。",
                    "pending_agents": [name for name in state.get("agent_tasks", {}) if name not in state.get("passed_agents", set())],
                }
            )

            # 6.1 Agent 投票。核心工作流会跳过已经通过的 Agent，只让仍有
            # 争议的 Agent 继续审查当前 summary。
            updates = await asyncio.to_thread(core.patient_vote_node, state)
            state.update(updates)
            round_votes = vote_trace(state)
            vote_history.extend(round_votes)
            yield sse(
                {
                    "event": "votes",
                    "step": "vote",
                    "status": "success",
                    "round": current_round,
                    "votes": round_votes,
                }
            )

            # 如果没有待审 Agent，route_after_vote 会直接结束整条 patient flow。
            if core.route_after_vote(state) == "finish":
                break

            # 6.2 程序侧评估投票。不是所有 reject 都能进入 Judge；核心工作流会检查
            # 字段权限、证据、fix_action、轮次策略，过滤掉越权或低价值反对。
            updates = await asyncio.to_thread(core.patient_evaluate_votes_node, state)
            state.update(updates)
            round_objections = [
                {**item, "round": current_round, "label": AGENT_LABELS.get(item.get("agent", ""), item.get("agent", ""))}
                for item in state.get("objections", [])
            ]
            objection_history.extend(round_objections)
            yield sse(
                {
                    "event": "objections",
                    "step": "evaluate_votes",
                    "status": "success" if not round_objections else "reject",
                    "round": current_round,
                    "objections": round_objections,
                    "passed_agents": sorted(list(state.get("passed_agents", set()))),
                }
            )

            # 如果评估后没有有效 objection，本轮通过，流程结束。
            if core.route_after_evaluate(state) == "finish":
                break

            # 6.3 Judge 只处理有效 objection，生成最小 patch，并把修改后的
            # summary 写回 state；patch_trace 用于前端展示 before/after。
            yield sse({"event": "status", "step": "judge_refine", "status": "running", "round": current_round, "message": "Judge 正在受理有效反对意见并生成 patch。"})
            updates, patch_trace = await asyncio.to_thread(demo_judge_node, state)
            state.update(updates)
            patch_history.append(patch_trace)
            if state.get("current_summary"):
                state["current_summary"] = sanitize_summary_values(state["current_summary"])
            yield sse(
                {
                    "event": "patches",
                    "step": "judge_refine",
                    "status": "success" if patch_trace.get("applied_count") else "info",
                    "round": current_round,
                    "patch": patch_trace,
                    "summary": state.get("current_summary", {}),
                }
            )

            # Judge 应用 patch 后，如果还没达到上限，会回到下一轮 vote；
            # 否则结束。
            if core.route_after_judge(state) == "finish":
                break

        # 阶段 7：收束最终结果。这里把所有历史轨迹聚合成字段解释，然后
        # 一次性推给前端，让用户能逐字段点击审计。
        final_summary = sanitize_summary_values(state.get("current_summary", {}))
        explanations = build_field_explanations(final_summary, evidence_trace, vote_history, objection_history, patch_history)
        quality_checks = build_quality_checks(final_summary, agent_data_content)
        trace_counts = summarize_0615_trace(state.get("trace", {}))
        cost_time = round(time.time() - started_at, 2)
        yield sse(
            {
                "event": "final",
                "step": "final",
                "status": "success",
                "message": "交互式流程完成。",
                "patient_id": patient_id,
                "summary": final_summary,
                "summary_text": format_summary_text(final_summary),
                "field_explanations": explanations,
                "vote_history": vote_history,
                "objection_history": objection_history,
                "patch_history": patch_history,
                "evidence": evidence_trace,
                "trace": state.get("trace", {}),
                "trace_counts": trace_counts,
                "quality_checks": quality_checks,
                "kg_trace": kg_trace,
                "final_status": state.get("final_status", ""),
                "accepted_reject_count": trace_counts.get("accepted_reject_count", 0),
                "filtered_reject_count": trace_counts.get("filtered_reject_count", 0),
                "patch_count": trace_counts.get("patch_count", 0),
                "applied_patch_count": trace_counts.get("applied_patch_count", 0),
                "cost_time": cost_time,
                "vote_rounds": int(state.get("actual_vote_rounds", state.get("round_idx", 0) + 1)),
            }
        )
    except Exception as exc:
        # 任何未预期异常都转成 SSE error，不让浏览器一直卡在“生成中”。
        traceback.print_exc()
        yield sse({"event": "error", "step": "runtime", "message": f"Demo 管线异常：{type(exc).__name__}: {exc}"})
    finally:
        # 核心工作流里 TIME_TRACKER 是全局对象；单次 demo 结束后清理当前患者记录，
        # 避免下一次运行复用到旧的耗时统计。
        patient_id = state.get("patient_id") if isinstance(state, dict) else None
        if patient_id:
            core.TIME_TRACKER.clear(patient_id)


def extract_single_patient_id(df: pd.DataFrame) -> str:
    """盲审接口中从当前病例文件提取唯一患者 ID。"""

    ids = collect_patient_ids([df])
    return ids[0] if len(ids) == 1 else ""


def extract_course_section(text: str) -> str:
    """从完整出院小结文本中抽取“诊疗经过”段落。

    盲审只比较核心叙事字段，而不是把姓名、诊断、医嘱等字段暴露给评审；
    因此需要从原始出院小结和生成终稿中提取同一段落。
    """

    text = normalize_text_for_compare(text)
    if not text:
        return ""
    # 同时兼容“诊疗经过（包括手术情况及日期）”完整字段名和简写“诊疗经过”。
    patterns = [
        r"诊疗经过（包括手术情况及日期）[：:\s]*(.*?)(?=\n?【?出院诊断|出院诊断[：:]|出院情况[：:]|出院医嘱[：:]|医师签名[：:]|$)",
        r"诊疗经过[：:\s]*(.*?)(?=\n?出院诊断[：:]|出院情况[：:]|出院医嘱[：:]|医师签名[：:]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.DOTALL)
        if match:
            return match.group(1).strip()
    return ""


def extract_course_from_discharge_df(df_discharge: pd.DataFrame, target_id: str) -> str:
    """在原始出院小结 Excel 中找到当前患者，并抽取诊疗经过段落。"""

    for _, row in df_discharge.iterrows():
        if row_value(row, 0) != target_id:
            continue
        content = content_after_label(row) or longest_content_cell(row, 1)
        section = extract_course_section(content)
        if section:
            return section
    return ""


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """返回交互式 demo 首页。"""

    return templates.TemplateResponse("demo_langgraph.html", {"request": request})


@app.post("/api/demo/run")
async def run_demo(
    file_adm: Optional[UploadFile] = File(None),
    file_round: Optional[UploadFile] = File(None),
    file_exam: Optional[UploadFile] = File(None),
    file_lab: Optional[UploadFile] = File(None),
    files_adm: Optional[List[UploadFile]] = File(None),
    files_round: Optional[List[UploadFile]] = File(None),
    files_exam: Optional[List[UploadFile]] = File(None),
    files_lab: Optional[List[UploadFile]] = File(None),
    max_loops: int = Form(3),
):
    """启动主 demo 流程的 SSE 接口。

    前端通过 fetch 读取这个接口的 streaming body；后端边跑 0604 节点边
    yield SSE 事件，实现“正在生成/证据/投票/patch/终稿”的实时刷新。
    """

    adm_uploads = select_primary_admission_upload(merge_uploads(file_adm, files_adm))
    round_uploads = merge_uploads(file_round, files_round)
    exam_uploads = select_preferred_exam_uploads(merge_uploads(file_exam, files_exam))
    lab_uploads = select_preferred_lab_uploads(merge_uploads(file_lab, files_lab))
    if not all([adm_uploads, round_uploads, exam_uploads, lab_uploads]):
        async def missing_file_stream():
            yield sse({"event": "error", "step": "upload", "message": "请至少提供入院/首次病程、查房、检查、检验四类材料。"})

        return StreamingResponse(missing_file_stream(), media_type="text/event-stream")

    return StreamingResponse(
        run_demo_stream(adm_uploads, round_uploads, exam_uploads, lab_uploads, max_loops),
        media_type="text/event-stream",
    )


@app.post("/api/demo/compare-course")
async def compare_course(
    file_adm: UploadFile = File(...),
    file_discharge: UploadFile = File(...),
    generated_final_text: str = Form(...),
):
    """生成盲审 A/B 对比所需的两段诊疗经过。

    这个接口不保存选择结果，只返回原始版与生成版文本；前端负责随机打乱
    A/B，并在用户点击后才揭示真实来源，保留原 0324 界面的盲审思想。
    """

    try:
        # 用当前病例文件确定 patient_id，再确保原始出院小结里确实包含同一 ID。
        df_adm, df_discharge = await asyncio.gather(read_excel_upload(file_adm), read_excel_upload(file_discharge))
        patient_id = extract_single_patient_id(df_adm)
        if not patient_id:
            return {"success": False, "message": "无法从当前病例文件中识别唯一住院号。"}

        discharge_ids = set(collect_patient_ids([df_discharge]))
        if patient_id not in discharge_ids:
            return {"success": False, "message": f"原始出院小结中未找到当前病例 ID：{patient_id}"}

        original_course = extract_course_from_discharge_df(df_discharge, patient_id)
        generated_course = extract_course_section(generated_final_text)
        if not original_course:
            return {"success": False, "message": "原始出院小结中未提取到诊疗经过。"}
        if not generated_course:
            return {"success": False, "message": "当前终稿中未提取到诊疗经过。"}
        return {
            "success": True,
            "patient_id": patient_id,
            "original_course": original_course,
            "generated_course": generated_course,
        }
    except Exception as exc:
        return {"success": False, "message": f"对比失败：{exc}"}


if __name__ == "__main__":
    import uvicorn

    # 允许用户在已激活 bishe 环境后直接运行 ``python demo_app.py``，
    # 不必手写完整 uvicorn 命令。
    uvicorn.run("demo_app:app", host="127.0.0.1", port=8001, reload=False)



