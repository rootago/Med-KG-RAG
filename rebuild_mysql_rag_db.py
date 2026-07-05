# rebuild_mysql_rag_db.py
import json
import re
import os
import pymysql
import time
import argparse
import concurrent.futures
import uuid
from tqdm import tqdm
from openai import OpenAI

# ==============================================================================
# 1. OpenAI / Embedding Client
# ==============================================================================
client = OpenAI(
    api_key=os.getenv("BISHE_EMBEDDING_API_KEY") or os.getenv("BISHE_API_KEYS", "").split(",")[0].strip(),
    base_url=os.getenv("BISHE_LLM_BASE_URL", "https://api.siliconflow.cn/v1")
)

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"

# ==============================================================================
# 2. DB Config
# ==============================================================================
db_config = {
    'host': os.getenv('BISHE_DB_HOST', '127.0.0.1'),
    'port': int(os.getenv('BISHE_DB_PORT', '3306')),
    'user': os.getenv('BISHE_DB_USER', 'root'),
    'password': os.getenv('BISHE_DB_PASSWORD', ''),
    'database': os.getenv('BISHE_DB_NAME', 'bishe'),
    'charset': os.getenv('BISHE_DB_CHARSET', 'utf8mb4')
}

# ==============================================================================
# 3. DB Init
# ==============================================================================

def reset_db():
    conn = pymysql.connect(**db_config)
    cursor = conn.cursor()

    # 先删旧表（你原来的）
    cursor.execute("DROP TABLE IF EXISTS patient_vectors")

    # 再删新表（如果之前建过）
    cursor.execute("DROP TABLE IF EXISTS patient_evidence_chunks")
    cursor.execute("DROP TABLE IF EXISTS patient_source_records")

    # 完整父记录表
    cursor.execute("""
        CREATE TABLE patient_source_records (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            patient_id VARCHAR(50) NOT NULL,
            source_name VARCHAR(100) NOT NULL,
            source_type VARCHAR(50) NOT NULL,
            record_time VARCHAR(50) DEFAULT '',
            title VARCHAR(255) DEFAULT '',
            full_text LONGTEXT NOT NULL,
            raw_json JSON NULL,
            import_key VARCHAR(64) DEFAULT NULL,
            INDEX idx_patient_id (patient_id),
            INDEX idx_source_type (source_type),
            INDEX idx_import_key (import_key)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)

    # 可检索chunk表
    cursor.execute("""
        CREATE TABLE patient_evidence_chunks (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            patient_id VARCHAR(50) NOT NULL,
            source_record_id BIGINT NOT NULL,
            source_name VARCHAR(100) NOT NULL,
            source_type VARCHAR(50) NOT NULL,
            record_time VARCHAR(50) DEFAULT '',
            anchor_date VARCHAR(50) DEFAULT '',
            chunk_type VARCHAR(50) DEFAULT '',
            chunk_index INT NOT NULL,
            chunk_text TEXT NOT NULL,
            vector JSON NOT NULL,
            INDEX idx_patient_id (patient_id),
            INDEX idx_source_record_id (source_record_id),
            INDEX idx_source_type (source_type),
            INDEX idx_anchor_date (anchor_date)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
    """)

    conn.commit()
    return conn

# ==============================================================================
# 4. Source Type Mapping
# ==============================================================================

def normalize_source_type(src: str) -> str:
    src = src or ""
    if "出院小结" in src:
        return "discharge_summary"
    if "入院记录" in src:
        return "admission_note"
    if "首次病程录" in src:
        return "first_course_record"
    if "查房记录" in src:
        return "progress_note"
    if "检查报告" in src:
        return "exam_report"
    if "检验报告" in src:
        return "lab_report"
    return "other"

# ==============================================================================
# 5. Utility
# ==============================================================================

DATE_PATTERNS = [
    re.compile(r'(?P<date>\d{4}-\d{2}-\d{2})'),
    re.compile(r'(?P<date>\d{4}\.\d{2}\.\d{2})'),
    re.compile(r'(?P<date>\d{2}-\d{2})')
]

SECTION_HEADERS = [
    "出院当天或出院前日上级医师查房录",
    "入院48小时主治医师第一次诊断：",
    "诊断及诊断依据：",
    "补充的病史和体征：",
    "病情分析讨论：",
    "首次病程记录",
    "初步诊断：",
    "鉴别诊断：",
    "出院诊断：",
    "诊疗计划：",
    "诊疗意见：",
    "治疗方案：",
    "辅助检查：",
    "辅 助 检 查",
    "病程记录：",
    "体格检查",
    "查体：",
    "主诉：",
    "现病史：",
    "目前情况：",
    "出院医嘱：",
    "诊断："
]

EXAM_KEYWORDS = [
    "CT检查报告", "彩超检查报告", "超声心动图", "MR检查报告", "MRI",
    "常规心电图检查报告", "动态心电图记录", "普放检查报告", "肺功能"
]

LAB_KEYWORDS = [
    "血常规", "尿常规", "大便常规", "生化电解质", "生化常规", "血凝",
    "凝血", "心肌酶", "心梗三项", "糖化血红蛋白", "免疫检验报告",
    "呼吸五项", "B型钠尿肽", "降钙素原", "痰真菌涂片", "痰抗酸杆菌涂片",
    "分子检验报告", "胸水常规", "胸水真菌涂片", "胸水细菌涂片"
]

def normalize_date_text(date_str: str, fallback_year: str = "") -> str:
    if not date_str:
        return ""
    date_str = date_str.strip()
    if re.fullmatch(r'\d{4}\.\d{2}\.\d{2}', date_str):
        return date_str.replace('.', '-')
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', date_str):
        return date_str
    if re.fullmatch(r'\d{2}-\d{2}', date_str):
        if fallback_year:
            return f"{fallback_year}-{date_str}"
    return date_str

def extract_first_date(text: str, fallback_year: str = "") -> str:
    if not text:
        return ""
    for p in DATE_PATTERNS:
        m = p.search(text)
        if m:
            return normalize_date_text(m.group("date"), fallback_year=fallback_year)
    return ""

def get_record_year(record_time: str) -> str:
    if not record_time:
        return ""
    m = re.match(r'(\d{4})-\d{2}-\d{2}', record_time)
    return m.group(1) if m else ""

def sanitize_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# ==============================================================================
# 6. Weak Section Split
# ==============================================================================

def split_by_section_headers(text: str):
    """
    修正版弱规则拆段：
    1. 长标题优先
    2. 不允许短标题匹配到长标题内部
    3. 采用从左到右扫描 + 最长匹配
    """
    text = sanitize_text(text)
    if not text:
        return []

    # 按长度从长到短排序，保证长标题优先
    sorted_headers = sorted(SECTION_HEADERS, key=len, reverse=True)

    matches = []
    i = 0
    n = len(text)

    while i < n:
        matched_header = None

        for header in sorted_headers:
            if text.startswith(header, i):
                matched_header = header
                break

        if matched_header:
            matches.append((i, matched_header))
            i += len(matched_header)  # 跳过整段标题，避免内部重叠匹配
        else:
            i += 1

    # 如果一个标题都没匹配到，整段返回
    if not matches:
        return [{
            "section_type": "full_text",
            "section_title": "",
            "section_text": text
        }]

    sections = []

    # 保留第一个标题前面的前缀
    first_start = matches[0][0]
    if first_start > 0:
        prefix = text[:first_start].strip()
        if prefix:
            sections.append({
                "section_type": "preface",
                "section_title": "",
                "section_text": prefix
            })

    # 正式切段
    for idx, (start, header) in enumerate(matches):
        end = matches[idx + 1][0] if idx + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            sections.append({
                "section_type": classify_section_type(header),
                "section_title": header,
                "section_text": section_text
            })

    return sections

def classify_section_type(header: str) -> str:
    if header in ("查体：", "体格检查"):
        return "physical"
    if header in ("辅助检查：", "辅 助 检 查"):
        return "auxiliary_exam"
    if header in ("诊疗计划：", "诊疗意见：", "治疗方案："):
        return "plan"
    if header in ("诊断及诊断依据：", "初步诊断：", "出院诊断：", "诊断："):
        return "diagnosis"
    if header in ("病程记录：", "补充的病史和体征：", "现病史：", "主诉：", "病情分析讨论：", "鉴别诊断：", "目前情况：", "出院医嘱："):
        return "narrative"
    return "other"

# ==============================================================================
# 7. Auxiliary Exam Split
# ==============================================================================

def split_auxiliary_section(section_text: str, record_time: str):
    """
    修正版辅助检查拆分：
    - 不直接按日期 split
    - 改为扫描式切分
    - 支持 anchor_date 继承
    - 尽量把同一日期/同一类型的内容聚合
    """
    text = sanitize_text(section_text)
    if not text:
        return []

    # 去掉前导标题，避免单独生成“辅助检查”这种没意义块
    text = re.sub(r'^(辅助检查：|辅 助 检 查)', '', text).strip()

    if not text:
        return []

    year = get_record_year(record_time)

    # 先做稳健的小片段切分
    units = secondary_split_aux_part(text)

    chunks = []
    current_buffer = ""
    current_anchor = record_time
    current_type = None

    def flush():
        nonlocal current_buffer, current_anchor, current_type, chunks
        buf = sanitize_text(current_buffer)
        if not buf:
            current_buffer = ""
            current_type = None
            return

        # 避免把纯标题或极短垃圾片段写进去
        if buf in {"辅助检查", "辅助检查：", "辅 助 检 查"}:
            current_buffer = ""
            current_type = None
            return

        if re.fullmatch(r'[\d\-]+', buf) and len(buf) <= 8:
            current_buffer = ""
            current_type = None
            return

        chunks.append({
            "chunk_type": current_type or detect_aux_chunk_type(buf),
            "anchor_date": current_anchor or record_time,
            "chunk_text": buf
        })
        current_buffer = ""
        current_type = None

    for unit in units:
        unit = sanitize_text(unit)
        if not unit:
            continue

        found_date = extract_first_date(unit, fallback_year=year)
        unit_type = detect_aux_chunk_type(unit)

        # 规则1：如果本单元出现了明确日期，通常意味着一个新的证据子块开始
        if found_date:
            # 先结算之前缓冲
            flush()
            current_anchor = found_date
            current_type = unit_type
            current_buffer = unit
            continue

        # 规则2：如果没日期，但当前还没开始缓冲，直接新开
        if not current_buffer:
            current_anchor = current_anchor or record_time
            current_type = unit_type
            current_buffer = unit
            continue

        # 规则3：如果类型变了（exam_inline / lab_inline / auxiliary_exam），优先起新块
        if unit_type != current_type:
            flush()
            current_type = unit_type
            current_buffer = unit
            continue

        # 规则4：同类型继续拼，但避免过长
        if len(current_buffer) + len(unit) > 260:
            flush()
            current_type = unit_type
            current_buffer = unit
        else:
            current_buffer += " " + unit

    # 收尾
    flush()

    # 保底：如果一个都没切出来，就整段返回
    if not chunks:
        chunks.append({
            "chunk_type": "auxiliary_exam",
            "anchor_date": record_time,
            "chunk_text": text
        })

    return chunks

def detect_aux_chunk_type(text: str) -> str:
    text = sanitize_text(text)

    for kw in EXAM_KEYWORDS:
        if kw in text:
            return "exam_inline"

    for kw in LAB_KEYWORDS:
        if kw in text:
            return "lab_inline"

    return "auxiliary_exam"

def secondary_split_aux_part(text: str):
    """
    更稳的辅助检查二次切分：
    1. 不再按日期直接 split，避免把 2020-12-17 切碎
    2. 先按换行切
    3. 再按中文句号/分号切
    4. 最后按长度合并
    """
    text = sanitize_text(text)
    if not text:
        return []

    # 第一步：先按换行拆
    raw_units = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue

        # 再按句号/分号做温和切分，但保留标点后的语义
        pieces = re.split(r'(?<=[。；])', line)
        for p in pieces:
            p = p.strip()
            if p:
                raw_units.append(p)

    if not raw_units:
        return [text]

    # 第二步：按长度合并，避免过短碎片
    merged = []
    current = ""

    for unit in raw_units:
        # 如果当前为空，直接放入
        if not current:
            current = unit
            continue

        # 如果当前很短，就优先拼接
        if len(current) < 25:
            current += " " + unit
            continue

        # 如果这个 unit 自己以明确日期开头，且 current 已经不短，则单独起块
        if re.match(r'^\d{4}-\d{2}-\d{2}\b', unit) or re.match(r'^\d{2}-\d{2}\b', unit):
            merged.append(current.strip())
            current = unit
            continue

        # 如果累计太长，就结算
        if len(current) + len(unit) > 240:
            merged.append(current.strip())
            current = unit
        else:
            current += " " + unit

    if current.strip():
        merged.append(current.strip())

    # 过滤掉明显垃圾碎片
    cleaned = []
    for m in merged:
        m = m.strip()
        if not m:
            continue
        # 避免 "20" / "20-" 这种残片
        if re.fullmatch(r'[\d\-]+', m) and len(m) <= 8:
            continue
        cleaned.append(m)

    return cleaned if cleaned else [text]

# ==============================================================================
# 8. Generic Narrative Chunking
# ==============================================================================

def chunk_long_text(text: str, max_length: int = 220):
    text = sanitize_text(text)
    if not text:
        return []

    pieces = re.split(r'(?<=[。；\n])', text)
    pieces = [p.strip() for p in pieces if p.strip()]

    chunks = []
    current = ""

    for p in pieces:
        if len(current) + len(p) > max_length and current:
            chunks.append(current.strip())
            current = p
        else:
            current += p

    if current.strip():
        chunks.append(current.strip())

    return chunks

# ==============================================================================
# 9. Build full_text for source record
# ==============================================================================

def build_full_text(item: dict) -> str:
    src = item.get("来源", "")
    if "内容" in item:
        return sanitize_text(item.get("内容", ""))

    if "检查报告" in src:
        t = item.get("时间", "")
        xm = item.get("检查项目", "")
        bw = item.get("部位", "")
        sj = sanitize_text(item.get("检查所见", ""))
        jl = sanitize_text(item.get("检查结论", ""))
        return sanitize_text(
            f"时间：{t}\n来源：检查报告\n部位：{bw}\n检查项目：{xm}\n检查所见：{sj}\n检查结论：{jl}"
        )

    if "检验报告" in src:
        t = item.get("时间", "")
        xm = item.get("检验项目", "")
        metrics = item.get("指标数据", {}) or {}
        metrics_text = "；".join([f"{k}:{v}" for k, v in metrics.items()])
        return sanitize_text(
            f"时间：{t}\n来源：检验报告\n检验项目：{xm}\n指标数据：{metrics_text}"
        )

    return sanitize_text(json.dumps(item, ensure_ascii=False))

# ==============================================================================
# 10. Generate retrievable chunks per source record
# ==============================================================================

def build_chunks_for_item(item: dict):
    src = item.get("来源", "")
    source_type = normalize_source_type(src)
    record_time = item.get("记录时间") or item.get("时间", "") or ""

    chunks = []

    # 出院小结 / 死亡记录 不参与RAG证据库（一般作为目标文书）
    if source_type in ("discharge_summary",):
        return chunks

    # 检查报告
    if source_type == "exam_report":
        t = item.get("时间", "") or record_time
        xm = item.get("检查项目", "")
        bw = item.get("部位", "")
        sj = sanitize_text(item.get("检查所见", ""))
        jl = sanitize_text(item.get("检查结论", ""))

        summary = sanitize_text(f"{t} 检查报告 部位：{bw} 检查项目：{xm} 检查结论：{jl}")
        findings = sanitize_text(f"{t} 检查报告 部位：{bw} 检查项目：{xm} 检查所见：{sj}")

        if summary:
            chunks.append({
                "chunk_type": "exam_summary",
                "anchor_date": t,
                "chunk_text": summary
            })
        if findings:
            for idx, part in enumerate(chunk_long_text(findings, max_length=220)):
                chunks.append({
                    "chunk_type": "exam_findings",
                    "anchor_date": t,
                    "chunk_text": part
                })
        return chunks

    # 检验报告
    if source_type == "lab_report":
        t = item.get("时间", "") or record_time
        xm = item.get("检验项目", "")
        metrics = item.get("指标数据", {}) or {}
        metrics_list = [f"{k}:{v}" for k, v in metrics.items()]

        summary = sanitize_text(f"{t} 检验报告 检验项目：{xm} 指标数据：{'；'.join(metrics_list)}")
        if summary:
            chunks.append({
                "chunk_type": "lab_summary",
                "anchor_date": t,
                "chunk_text": summary
            })

        chunk_size = 8
        for i in range(0, len(metrics_list), chunk_size):
            part = "；".join(metrics_list[i:i + chunk_size])
            chunks.append({
                "chunk_type": "lab_metrics",
                "anchor_date": t,
                "chunk_text": sanitize_text(f"{t} 检验报告 检验项目：{xm} 指标：{part}")
            })
        return chunks

    # 入院记录 / 首次病程录 / 查房记录 / 其他文本记录
    if "内容" in item:
        full_text = sanitize_text(item["内容"])
        sections = split_by_section_headers(full_text)

        if not sections:
            for part in chunk_long_text(full_text, max_length=220):
                chunks.append({
                    "chunk_type": "narrative",
                    "anchor_date": record_time,
                    "chunk_text": part
                })
            return chunks

        for sec in sections:
            stype = sec["section_type"]
            stext = sanitize_text(sec["section_text"])

            if not stext:
                continue

            if stype == "auxiliary_exam":
                aux_chunks = split_auxiliary_section(stext, record_time=record_time)
                chunks.extend(aux_chunks)
            elif stype == "physical":
                for part in chunk_long_text(stext, max_length=220):
                    chunks.append({
                        "chunk_type": "physical",
                        "anchor_date": record_time,
                        "chunk_text": part
                    })
            elif stype == "diagnosis":
                for part in chunk_long_text(stext, max_length=220):
                    chunks.append({
                        "chunk_type": "diagnosis",
                        "anchor_date": record_time,
                        "chunk_text": part
                    })
            elif stype == "plan":
                for part in chunk_long_text(stext, max_length=220):
                    chunks.append({
                        "chunk_type": "plan",
                        "anchor_date": record_time,
                        "chunk_text": part
                    })
            else:
                for part in chunk_long_text(stext, max_length=220):
                    chunks.append({
                        "chunk_type": stype if stype else "narrative",
                        "anchor_date": record_time,
                        "chunk_text": part
                    })

        return chunks

    return chunks

# ==============================================================================
# 11. Insert source record
# ==============================================================================

SOURCE_RECORD_INSERT_SQL = """
    INSERT INTO patient_source_records
    (patient_id, source_name, source_type, record_time, title, full_text, raw_json, import_key)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""

CHUNK_INSERT_SQL = """
    INSERT INTO patient_evidence_chunks
    (patient_id, source_record_id, source_name, source_type, record_time, anchor_date,
     chunk_type, chunk_index, chunk_text, vector)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

def build_source_record_row(pid: str, item: dict):
    src = item.get("来源", "")
    source_type = normalize_source_type(src)
    record_time = item.get("记录时间") or item.get("时间", "") or ""
    import_key = uuid.uuid4().hex

    full_text = build_full_text(item)
    raw_json_str = json.dumps(item, ensure_ascii=False)

    if "内容" in item:
        text = sanitize_text(item["内容"])
        first_line = text.split("\n")[1] if "\n" in text else src
        title = first_line[:200]
    else:
        title = f"{src}-{item.get('检查项目') or item.get('检验项目') or ''}"[:200]

    return (
        pid,
        src,
        source_type,
        record_time,
        title,
        full_text,
        raw_json_str,
        import_key
    )

def insert_source_record(cursor, pid: str, item: dict):
    cursor.execute(SOURCE_RECORD_INSERT_SQL, build_source_record_row(pid, item))
    return cursor.lastrowid

def bulk_insert_source_records(cursor, rows):
    if not rows:
        return []

    executemany_with_retry(cursor, SOURCE_RECORD_INSERT_SQL, rows, label="source_records")
    import_keys = [row[-1] for row in rows]
    placeholders = ",".join(["%s"] * len(import_keys))
    cursor.execute(
        f"SELECT import_key, id FROM patient_source_records WHERE import_key IN ({placeholders})",
        import_keys
    )
    id_map = dict(cursor.fetchall())
    if len(id_map) != len(import_keys):
        raise RuntimeError(f"父记录 ID 映射数量不匹配：expected={len(import_keys)}, actual={len(id_map)}")
    source_ids = [id_map[key] for key in import_keys]
    return source_ids

# ==============================================================================
# 12. Build DB
# ==============================================================================

def is_retryable_mysql_error(exc):
    code = exc.args[0] if getattr(exc, "args", None) else None
    return code in (1205, 1213) or "Deadlock" in str(exc) or "Lock wait timeout" in str(exc)

def executemany_with_retry(cursor, sql, data, label="", max_retries=5):
    for attempt in range(max_retries + 1):
        try:
            cursor.executemany(sql, data)
            return
        except Exception as exc:
            if not is_retryable_mysql_error(exc) or attempt >= max_retries:
                raise
            cursor.connection.rollback()
            wait_seconds = 0.2 * (attempt + 1)
            print(f"[MySQL Retry] {label} attempt={attempt + 1}/{max_retries}, error={exc}")
            time.sleep(wait_seconds)

def build_chunk_insert_data(batch, model=EMBEDDING_MODEL):
    texts = [row["chunk_text"] for row in batch]
    resp = client.embeddings.create(
        input=texts,
        model=model
    )

    if len(resp.data) != len(batch):
        raise RuntimeError(f"embedding 返回数量不匹配：expected={len(batch)}, actual={len(resp.data)}")

    insert_data = []
    indexed_embeddings = []
    for fallback_idx, emb in enumerate(resp.data):
        emb_idx = getattr(emb, "index", fallback_idx)
        emb_idx = fallback_idx if emb_idx is None else int(emb_idx)
        indexed_embeddings.append((emb_idx, emb))
    indexed_embeddings.sort(key=lambda item: item[0])

    for j, emb in indexed_embeddings:
        if j < 0 or j >= len(batch):
            raise RuntimeError(f"embedding index 越界：index={j}, batch_size={len(batch)}")
        vec_json = json.dumps(emb.embedding)
        row = batch[j]
        insert_data.append((
            row["patient_id"],
            row["source_record_id"],
            row["source_name"],
            row["source_type"],
            row["record_time"],
            row["anchor_date"],
            row["chunk_type"],
            row["chunk_index"],
            row["chunk_text"],
            vec_json
        ))
    return insert_data

def flush_chunk_rows(cursor, chunk_rows, batch_size=16, embedding_workers=1,
                     model=EMBEDDING_MODEL, sleep_seconds=0.05):
    if not chunk_rows:
        return 0

    batches = [chunk_rows[i:i + batch_size] for i in range(0, len(chunk_rows), batch_size)]
    total_inserted = 0
    max_workers = max(1, int(embedding_workers))
    print(f"[Flush] chunks={len(chunk_rows)}, embedding_batches={len(batches)}, workers={max_workers}")

    if max_workers == 1:
        for batch_idx, batch in enumerate(batches):
            try:
                insert_data = build_chunk_insert_data(batch, model=model)
                executemany_with_retry(cursor, CHUNK_INSERT_SQL, insert_data, label=f"chunks_batch_{batch_idx}")
                cursor.connection.commit()
                total_inserted += len(insert_data)
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
            except Exception as e:
                print(f"[Embedding Error] flush_batch={batch_idx}, rows={len(batch)}, error={e}")
                raise
        return total_inserted

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_batch_idx = {
            executor.submit(build_chunk_insert_data, batch, model): batch_idx
            for batch_idx, batch in enumerate(batches)
        }
        for future in concurrent.futures.as_completed(future_to_batch_idx):
            batch_idx = future_to_batch_idx[future]
            try:
                insert_data = future.result()
                executemany_with_retry(cursor, CHUNK_INSERT_SQL, insert_data, label=f"chunks_batch_{batch_idx}")
                cursor.connection.commit()
                total_inserted += len(insert_data)
            except Exception as e:
                print(f"[Embedding Error] flush_batch={batch_idx}, error={e}")
                raise

    return total_inserted

def parse_patient_ids(values):
    if not values:
        return []

    patient_ids = []
    for value in values:
        for item in str(value).split(","):
            item = item.strip()
            if item:
                patient_ids.append(item)
    return patient_ids

def build_source_entries_for_patient(pid, record):
    data_content = record.get("数据内容", [])
    source_entries = []

    for item in data_content:
        src = item.get("来源", "")
        source_type = normalize_source_type(src)

        # 出院小结可以不入库做RAG（你也可以保留作分析）
        if source_type == "discharge_summary":
            continue

        built_chunks = build_chunks_for_item(item)
        record_time = item.get("记录时间") or item.get("时间", "") or ""
        source_entries.append({
            "row": build_source_record_row(pid, item),
            "source_name": src,
            "source_type": source_type,
            "record_time": record_time,
            "chunks": built_chunks
        })

    return source_entries

def process_single_patient_for_db(pid, record, batch_size=16, embedding_workers=1,
                                  model=EMBEDDING_MODEL, sleep_seconds=0.05):
    conn = pymysql.connect(**db_config)
    cursor = conn.cursor()

    try:
        source_entries = build_source_entries_for_patient(pid, record)
        if not source_entries:
            return {
                "patient_id": pid,
                "source_records": 0,
                "chunks": 0,
                "error": None
            }

        source_ids = bulk_insert_source_records(cursor, [entry["row"] for entry in source_entries])
        conn.commit()

        chunk_rows = []
        for source_record_id, entry in zip(source_ids, source_entries):
            for idx, ch in enumerate(entry["chunks"]):
                chunk_rows.append({
                    "patient_id": pid,
                    "source_record_id": source_record_id,
                    "source_name": entry["source_name"],
                    "source_type": entry["source_type"],
                    "record_time": entry["record_time"],
                    "anchor_date": ch.get("anchor_date", "") or entry["record_time"],
                    "chunk_type": ch.get("chunk_type", "narrative"),
                    "chunk_index": idx,
                    "chunk_text": ch.get("chunk_text", "")
                })

        inserted_chunks = flush_chunk_rows(
            cursor,
            chunk_rows,
            batch_size=batch_size,
            embedding_workers=embedding_workers,
            model=model,
            sleep_seconds=sleep_seconds
        )
        conn.commit()

        return {
            "patient_id": pid,
            "source_records": len(source_ids),
            "chunks": inserted_chunks,
            "error": None
        }
    except Exception as e:
        conn.rollback()
        return {
            "patient_id": pid,
            "source_records": 0,
            "chunks": 0,
            "error": str(e)
        }
    finally:
        conn.close()

def build_database_for_patients(input_file="最终整合数据.json", batch_size=16,
                                flush_chunk_size=0, embedding_workers=1,
                                patient_workers=3,
                                limit=None, patient_ids=None,
                                model=EMBEDDING_MODEL, sleep_seconds=0.05):
    batch_size = max(1, int(batch_size))
    embedding_workers = max(1, int(embedding_workers))
    patient_workers = max(1, int(patient_workers))

    with open(input_file, 'r', encoding='utf-8') as f:
        full_json_data = json.load(f)

    patient_id_filter = set(patient_ids or [])
    selected_records = []

    for pid, record in full_json_data.items():
        if patient_id_filter and pid not in patient_id_filter:
            continue
        if limit is not None and len(selected_records) >= limit:
            break
        selected_records.append((pid, record))

    print(
        f"[Config] input={input_file}, patients={len(selected_records)}, "
        f"embed_batch_size={batch_size}, patient_workers={patient_workers}, "
        f"embedding_workers_per_patient={embedding_workers}, model={model}"
    )

    if not selected_records:
        print("没有匹配到需要处理的病人，数据库未重建。")
        return

    init_conn = reset_db()
    init_conn.close()

    total_chunks = 0
    total_source_records = 0
    error_count = 0

    if patient_workers == 1:
        iterator = tqdm(selected_records, desc="Rebuilding MySQL DB")
        for pid, record in iterator:
            result = process_single_patient_for_db(
                pid,
                record,
                batch_size=batch_size,
                embedding_workers=embedding_workers,
                model=model,
                sleep_seconds=sleep_seconds
            )
            total_source_records += result["source_records"]
            total_chunks += result["chunks"]
            if result["error"]:
                error_count += 1
                print(f"[Patient Error] patient={pid}, error={result['error']}")
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=patient_workers) as executor:
            future_to_pid = {
                executor.submit(
                    process_single_patient_for_db,
                    pid,
                    record,
                    batch_size,
                    embedding_workers,
                    model,
                    sleep_seconds
                ): pid
                for pid, record in selected_records
            }
            for future in tqdm(
                concurrent.futures.as_completed(future_to_pid),
                total=len(future_to_pid),
                desc="Rebuilding MySQL DB"
            ):
                pid = future_to_pid[future]
                try:
                    result = future.result()
                except Exception as e:
                    result = {
                        "patient_id": pid,
                        "source_records": 0,
                        "chunks": 0,
                        "error": str(e)
                    }

                total_source_records += result["source_records"]
                total_chunks += result["chunks"]
                if result["error"]:
                    error_count += 1
                    print(f"[Patient Error] patient={pid}, error={result['error']}")

    print(
        f"数据库重建完成，父记录数量：{total_source_records}，"
        f"总 chunks 数量：{total_chunks}，失败病人数：{error_count}"
    )

# ==============================================================================
# 13. Main
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="批量重建 MySQL RAG 证据库")
    parser.add_argument("--input", default="最终整合数据.json", help="输入 JSON 文件")
    parser.add_argument("--embed-batch-size", type=int, default=16, help="单次 embedding 的 chunk 数")
    parser.add_argument("--flush-chunk-size", type=int, default=0, help="兼容旧参数；当前始终按病人隔离，不跨病人混批")
    parser.add_argument("--patient-workers", type=int, default=3, help="并发处理的病人数")
    parser.add_argument("--embedding-workers", type=int, default=1, help="每个病人内部并发 embedding 批次数；通常保持 1")
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="embedding 模型名")
    parser.add_argument("--sleep", type=float, default=0.05, help="串行 embedding 时每批之间暂停秒数")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个病人，便于小批测试")
    parser.add_argument("--patient-id", action="append", default=None, help="只处理指定病人 ID；可重复或逗号分隔")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    print("开始重建数据库：删除旧表并按新规则批量建库...")
    build_database_for_patients(
        input_file=args.input,
        batch_size=args.embed_batch_size,
        flush_chunk_size=args.flush_chunk_size,
        embedding_workers=args.embedding_workers,
        patient_workers=args.patient_workers,
        limit=args.limit,
        patient_ids=parse_patient_ids(args.patient_id),
        model=args.model,
        sleep_seconds=args.sleep
    )
    print("完成！")
