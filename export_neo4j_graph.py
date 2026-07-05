# -*- coding: utf-8 -*-
"""Export patient case graph records to Neo4j-compatible CSV files.

Data layout used by the project:

- MySQL RAG evidence database:
  ``patient_source_records`` stores parent clinical records and
  ``patient_evidence_chunks`` stores retrievable chunks/vectors.
- Neo4j graph database:
  stores lightweight patient/case/medical-term graph indexes.
- OpenCMKG:
  imported as reusable medical knowledge nodes in Neo4j.

The default ``auto`` mode reads MySQL first and falls back to the local Excel
demo only when MySQL has no records for the patient.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

import demo_app
import kg_adapter

try:
    import pymysql
except Exception:  # pragma: no cover - optional for Excel-only demo
    pymysql = None


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OPENCMKG_NODE_CSV = PROJECT_DIR / "neo4j_opencmkg_import" / "opencmkg_nodes.csv"
MYSQL_SOURCE_TABLE = "patient_source_records"
DEFAULT_SOURCE_MODE = "auto"

RECORD_SUBTYPE_LABELS: List[Tuple[str, str]] = [
    ("入院", "AdmissionRecord"),
    ("首次", "FirstCourseRecord"),
    ("查房", "RoundRecord"),
    ("检查", "ExamReport"),
    ("检验", "LabReport"),
    ("admission", "AdmissionRecord"),
    ("round", "RoundRecord"),
    ("exam", "ExamReport"),
    ("lab", "LabReport"),
]

SOURCE_TYPE_LABELS = {
    "admission_note": "AdmissionRecord",
    "first_course_record": "FirstCourseRecord",
    "progress_note": "RoundRecord",
    "exam_report": "ExamReport",
    "lab_report": "LabReport",
}

NODE_FIELDS = [
    "id",
    "layer",
    "node_type",
    "name",
    "patient_id",
    "encounter_id",
    "source_record_id",
    "source_db",
    "source_table",
    "sex",
    "age",
    "date",
    "source",
    "preview",
]


def _read_excel(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, dtype=str)


def _clean(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in {"nan", "none", "nat"} else text


def _safe_preview(text: Any, limit: int = 220) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1] + "..."


def _record_text(record: Dict[str, Any]) -> str:
    if record.get("_record_origin") == "mysql" and _clean(record.get("内容", "")):
        return _clean(record.get("内容", ""))
    return demo_app.serialize_record(record)


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _node_id(kind: str, value: str) -> str:
    return f"{kind}:{value}"


def _record_source(record: Dict[str, Any], filename: str = "") -> str:
    for key in ["来源", "source_name", "source", "Source", "鏉ユ簮"]:
        value = _clean(record.get(key, ""))
        if value:
            return value
    return filename or "临床资料"


def _record_date(record: Dict[str, Any]) -> str:
    for key in ["记录时间", "时间", "日期", "record_time", "date", "璁板綍鏃堕棿", "鏃堕棿"]:
        value = _clean(record.get(key, ""))
        if value:
            return value
    return ""


def _record_subtype(source: str, filename: str = "", source_type: str = "") -> str:
    if source_type in SOURCE_TYPE_LABELS:
        return SOURCE_TYPE_LABELS[source_type]
    text = f"{source} {filename}".lower()
    for keyword, label in RECORD_SUBTYPE_LABELS:
        if keyword.lower() in text:
            return label
    return "ClinicalRecord"


def _first_date(text: str) -> str:
    match = re.search(r"(20\d{2}[-/]\d{1,2}[-/]\d{1,2})", text or "")
    return match.group(1).replace("/", "-") if match else ""


def mysql_config_from_env() -> Dict[str, Any]:
    return {
        "host": os.getenv("BISHE_DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("BISHE_DB_PORT", "3306")),
        "user": os.getenv("BISHE_DB_USER", "root"),
        "password": os.getenv("BISHE_DB_PASSWORD", ""),
        "database": os.getenv("BISHE_DB_NAME", "bishe"),
        "charset": os.getenv("BISHE_DB_CHARSET", "utf8mb4"),
    }


def load_mysql_source_records(patient_id: str, db_config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Load production parent records from MySQL RAG evidence database."""

    if pymysql is None:
        print("[MySQL] pymysql is not installed; cannot read patient_source_records.")
        return []

    config = db_config or mysql_config_from_env()
    conn = None
    try:
        conn = pymysql.connect(**config, cursorclass=pymysql.cursors.DictCursor)
        with conn.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT id, patient_id, source_name, source_type, record_time,
                       title, full_text, raw_json
                FROM {MYSQL_SOURCE_TABLE}
                WHERE patient_id = %s
                ORDER BY record_time ASC, id ASC
                """,
                (patient_id,),
            )
            rows = cursor.fetchall()
    except Exception as exc:
        print(f"[MySQL] patient_source_records unavailable: {exc}")
        return []
    finally:
        if conn is not None:
            conn.close()

    records: List[Dict[str, Any]] = []
    for row in rows:
        raw_json = row.get("raw_json")
        if isinstance(raw_json, str):
            try:
                raw_json = json.loads(raw_json)
            except Exception:
                raw_json = {}
        elif raw_json is None:
            raw_json = {}

        record = dict(raw_json) if isinstance(raw_json, dict) else {}
        record.update(
            {
                "来源": row.get("source_name") or "",
                "source_name": row.get("source_name") or "",
                "source_type": row.get("source_type") or "",
                "记录时间": row.get("record_time") or "",
                "title": row.get("title") or "",
                "内容": row.get("full_text") or "",
                "source_record_id": str(row.get("id")),
                "_record_origin": "mysql",
                "_source_db": config.get("database", ""),
                "_source_table": MYSQL_SOURCE_TABLE,
            }
        )
        records.append(record)
    return records


def build_demo_data(sample_dir: Path, patient_id: str) -> List[Dict[str, Any]]:
    adm = [("admission.xlsx", _read_excel(sample_dir / "admission.xlsx"))]
    rounds = [("round.xlsx", _read_excel(sample_dir / "round.xlsx"))]
    exam = [("exam.xlsx", _read_excel(sample_dir / "exam.xlsx"))]
    lab = [("lab.xlsx", _read_excel(sample_dir / "lab.xlsx"))]
    data_content = demo_app.build_data_content(adm, rounds, exam, lab, patient_id)
    for index, record in enumerate(data_content, start=1):
        record.setdefault("source_record_id", f"local-{index}")
        record["_record_origin"] = "excel"
        record["_source_db"] = "local_excel_demo"
        record["_source_table"] = "sample_uploads"
    return data_content


def load_patient_records(source_mode: str, patient_id: str, sample_dir: Path) -> Tuple[List[Dict[str, Any]], str]:
    """Load patient records from MySQL, Excel, or auto mode."""

    mode = source_mode.lower()
    if mode not in {"auto", "mysql", "excel"}:
        raise ValueError("--source must be one of: auto, mysql, excel")

    if mode in {"auto", "mysql"}:
        mysql_records = load_mysql_source_records(patient_id)
        if mysql_records:
            return mysql_records, "mysql"
        if mode == "mysql":
            raise RuntimeError(f"MySQL has no patient_source_records for patient_id={patient_id}")
        print(f"[Source] No MySQL records for {patient_id}; falling back to Excel demo files.")

    return build_demo_data(sample_dir, patient_id), "excel"


def infer_patient_profile(
    data_content: List[Dict[str, Any]],
    patient_id: str,
    sample_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Infer basic patient/encounter attributes.

    In a hospital deployment these fields should come from patient master and
    encounter tables. The current project has MySQL RAG parent records, so this
    function infers only the minimal fields needed for graph indexing.
    """

    profile = {
        "patient_id": patient_id,
        "patient_name": "",
        "sex": "",
        "age": "",
        "admission_date": "",
    }

    if sample_dir and sample_dir.exists():
        for path in sorted(sample_dir.glob("*.xlsx")):
            try:
                df = _read_excel(path)
            except Exception:
                continue
            for _, row in df.iterrows():
                values = [_clean(value) for value in row.tolist()]
                if patient_id not in values:
                    continue
                for column, value in row.items():
                    column_name = str(column)
                    value_text = _clean(value)
                    if not value_text:
                        continue
                    if column_name in {"姓名", "患者姓名", "name", "Name"} and not profile["patient_name"]:
                        profile["patient_name"] = value_text
                    elif column_name in {"性别", "sex", "Sex"} and not profile["sex"]:
                        profile["sex"] = value_text
                    elif column_name in {"年龄", "age", "Age"} and not profile["age"]:
                        profile["age"] = value_text
                    elif column_name in {"入院日期", "入院时间"} and not profile["admission_date"]:
                        profile["admission_date"] = _first_date(value_text) or value_text

    joined_text = "\n".join(_record_text(record) for record in data_content)
    if not profile["sex"]:
        sex_match = re.search(r"(?:患者[，,、\s]*)?(男|女)(?:，|,|\s|$)", joined_text)
        if sex_match:
            profile["sex"] = sex_match.group(1)
    if not profile["age"]:
        age_match = re.search(r"(\d{1,3})\s*岁", joined_text)
        if age_match:
            profile["age"] = f"{age_match.group(1)}岁"
    if not profile["admission_date"]:
        dated_records = [
            _record_date(record) or _first_date(_record_text(record))
            for record in data_content
            if "入院" in _record_text(record) or "首次" in _record_source(record)
        ]
        profile["admission_date"] = next((date for date in dated_records if date), "")

    return profile


def _load_opencmkg_nodes(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _term_knowledge_links(case_entities: Set[str], opencmkg_nodes_path: Path) -> List[Dict[str, str]]:
    """Build local MedicalTerm -> existing OpenCMKG concept links."""

    knowledge_nodes = _load_opencmkg_nodes(opencmkg_nodes_path)
    if not knowledge_nodes:
        return []

    knowledge_by_name: Dict[str, List[Dict[str, str]]] = {}
    for node in knowledge_nodes:
        knowledge_by_name.setdefault(node.get("name", ""), []).append(node)

    rows: List[Dict[str, str]] = []
    seen = set()
    for entity in sorted(case_entities):
        aliases = set(kg_adapter.ENTITY_ALIASES.get(entity, set())) | {entity}
        exact_matches: List[Tuple[str, Dict[str, str], str]] = []
        fuzzy_matches: List[Tuple[str, Dict[str, str], str]] = []
        for alias in aliases:
            for node in knowledge_by_name.get(alias, []):
                exact_matches.append((alias, node, "exact"))
            if entity not in kg_adapter.DIAGNOSIS_TERMS and len(alias) >= 3:
                for node in knowledge_nodes:
                    name = node.get("name", "")
                    if name == alias:
                        continue
                    if alias in name or name in alias:
                        fuzzy_matches.append((alias, node, "fuzzy"))

        for alias, node, match_type in (exact_matches + fuzzy_matches)[:8]:
            key = (entity, node.get("id", ""))
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "medical_term": entity,
                    "knowledge_id": node.get("id", ""),
                    "knowledge_name": node.get("name", ""),
                    "match_alias": alias,
                    "match_type": match_type,
                }
            )
    return rows


def export_graph(
    data_content: List[Dict[str, Any]],
    patient_id: str,
    out_dir: Path,
    profile: Optional[Dict[str, str]] = None,
    opencmkg_nodes_path: Path = DEFAULT_OPENCMKG_NODE_CSV,
    source_label: str = "auto",
    replace_patient: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_path in out_dir.glob("*.csv"):
        stale_path.unlink()
    profile = profile or infer_patient_profile(data_content, patient_id)

    encounter_key = f"{patient_id}:{profile.get('admission_date') or 'current'}"
    patient_node_id = _node_id("patient", patient_id)
    encounter_node_id = _node_id("encounter", encounter_key)
    patient_name = profile.get("patient_name") or patient_id
    admission_date = profile.get("admission_date", "")

    nodes: Dict[str, Dict[str, Any]] = {
        patient_node_id: {
            "id": patient_node_id,
            "layer": "patient_entity",
            "node_type": "Patient",
            "name": patient_name,
            "patient_id": patient_id,
            "encounter_id": "",
            "source_record_id": "",
            "source_db": "",
            "source_table": "",
            "sex": profile.get("sex", ""),
            "age": profile.get("age", ""),
            "date": "",
            "source": f"{source_label}_patient_index",
            "preview": f"患者 {patient_name}（{patient_id}）",
        },
        encounter_node_id: {
            "id": encounter_node_id,
            "layer": "patient_entity",
            "node_type": "InpatientEncounter",
            "name": f"{patient_id} 本次住院",
            "patient_id": patient_id,
            "encounter_id": encounter_key,
            "source_record_id": "",
            "source_db": "",
            "source_table": "",
            "sex": "",
            "age": "",
            "date": admission_date,
            "source": f"{source_label}_encounter_index",
            "preview": f"住院事件：{patient_id}，入院日期：{admission_date or '未知'}",
        },
    }
    patient_encounter_rels = [{"start_id": patient_node_id, "end_id": encounter_node_id, "source": source_label}]
    encounter_record_rels = []
    record_term_rels = []

    case_entities: Set[str] = set()
    for index, record in enumerate(data_content, start=1):
        filename = _clean(record.get("filename", ""))
        source = _record_source(record, filename)
        source_type = _clean(record.get("source_type", ""))
        date = _record_date(record)
        subtype = _record_subtype(source, filename, source_type)
        text = _record_text(record)

        source_record_id = _clean(record.get("source_record_id", "")) or f"local-{index}"
        source_db = _clean(record.get("_source_db", ""))
        source_table = _clean(record.get("_source_table", ""))
        record_id = _node_id("record", f"{patient_id}:{source_record_id}")

        if record.get("_record_origin") == "mysql":
            title = _clean(record.get("title", ""))
            preview = f"{date} {source} {title}".strip()
        else:
            preview = _safe_preview(text)

        nodes[record_id] = {
            "id": record_id,
            "layer": "case_record",
            "node_type": subtype,
            "name": f"{date} {source}".strip() or source,
            "patient_id": patient_id,
            "encounter_id": encounter_key,
            "source_record_id": source_record_id,
            "source_db": source_db,
            "source_table": source_table,
            "sex": "",
            "age": "",
            "date": date,
            "source": source,
            "preview": _safe_preview(preview),
        }
        encounter_record_rels.append(
            {
                "start_id": encounter_node_id,
                "end_id": record_id,
                "source_record_id": source_record_id,
                "date": date,
                "source": source,
            }
        )

        for entity in kg_adapter.extract_entities(text):
            case_entities.add(entity)
            entity_id = _node_id("term", entity)
            nodes.setdefault(
                entity_id,
                {
                    "id": entity_id,
                    "layer": "medical_term",
                    "node_type": kg_adapter.entity_type(entity),
                    "name": entity,
                    "patient_id": "",
                    "encounter_id": "",
                    "source_record_id": "",
                    "source_db": "",
                    "source_table": "",
                    "sex": "",
                    "age": "",
                    "date": "",
                    "source": "kg_adapter",
                    "preview": entity,
                },
            )
            record_term_rels.append(
                {
                    "start_id": record_id,
                    "end_id": entity_id,
                    "date": date,
                    "source": source,
                    "source_record_id": source_record_id,
                }
            )

    term_term_rels = []
    for head, relation, tail in kg_adapter.KG_TRIPLES:
        if head in case_entities and tail in case_entities:
            term_term_rels.append(
                {
                    "start_id": _node_id("term", head),
                    "end_id": _node_id("term", tail),
                    "relation": relation,
                    "source": "kg_adapter",
                }
            )

    term_knowledge_links = _term_knowledge_links(case_entities, opencmkg_nodes_path)

    _write_csv(out_dir / "nodes.csv", NODE_FIELDS, nodes.values())
    _write_csv(out_dir / "patient_encounter_rels.csv", ["start_id", "end_id", "source"], patient_encounter_rels)
    _write_csv(
        out_dir / "encounter_record_rels.csv",
        ["start_id", "end_id", "source_record_id", "date", "source"],
        encounter_record_rels,
    )
    _write_csv(
        out_dir / "record_term_rels.csv",
        ["start_id", "end_id", "date", "source", "source_record_id"],
        record_term_rels,
    )
    _write_csv(out_dir / "term_term_rels.csv", ["start_id", "end_id", "relation", "source"], term_term_rels)
    _write_csv(
        out_dir / "term_knowledge_links.csv",
        ["medical_term", "knowledge_id", "knowledge_name", "match_alias", "match_type"],
        term_knowledge_links,
    )
    _write_import_cypher(out_dir, patient_id=patient_id, replace_patient=replace_patient)

    print(f"Exported Neo4j CSV files to: {out_dir}")
    print(f"Source mode used: {source_label}")
    print(f"Patient entities: 2")
    print(f"Clinical records: {len(encounter_record_rels)}")
    print(f"MENTIONS: {len(record_term_rels)}")
    print(f"Medical KG relations: {len(term_term_rels)}")
    print(f"MedicalTerm-KnowledgeConcept links: {len(term_knowledge_links)}")


def _relation_block(relation: str, rel_type: str) -> str:
    return f"""
LOAD CSV WITH HEADERS FROM 'file:///term_term_rels.csv' AS row
WITH row WHERE row.relation = '{relation}'
MATCH (h:MedicalTerm {{id: row.start_id}})
MATCH (t:MedicalTerm {{id: row.end_id}})
MERGE (h)-[r:{rel_type}]->(t)
SET r.source = row.source;
""".strip()


def _write_import_cypher(out_dir: Path, patient_id: str, replace_patient: bool) -> None:
    kg_rel_blocks = "\n\n".join(
        [
            _relation_block("has_symptom", "HAS_SYMPTOM"),
            _relation_block("recommended_exam", "RECOMMENDED_EXAM"),
            _relation_block("recommended_lab", "RECOMMENDED_LAB"),
            _relation_block("treated_by", "TREATED_BY"),
        ]
    )

    cleanup = f"""
// Replace only the current patient's case graph. OpenCMKG KnowledgeConcept nodes are preserved.
MATCH (p:Patient {{patient_id: '{patient_id}'}})-[:HAS_ENCOUNTER]->(e:Encounter)-[:HAS_RECORD]->(r:ClinicalRecord)
DETACH DELETE r;

MATCH (p:Patient {{patient_id: '{patient_id}'}})-[:HAS_ENCOUNTER]->(e:Encounter)
DETACH DELETE e;

MATCH (p:Patient {{patient_id: '{patient_id}'}})
DETACH DELETE p;

MATCH (m:MedicalTerm)
WHERE NOT ( (:ClinicalRecord)-[:MENTIONS]->(m) )
DETACH DELETE m;
""".strip() if replace_patient else "// Incremental upsert mode: no patient cleanup before MERGE."

    cypher = f"""// Import generated patient case graph CSV files.
// The graph stores a lightweight index over MySQL RAG records and OpenCMKG concepts.

CREATE CONSTRAINT patient_node_id IF NOT EXISTS FOR (n:Patient) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT encounter_node_id IF NOT EXISTS FOR (n:Encounter) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT record_node_id IF NOT EXISTS FOR (n:ClinicalRecord) REQUIRE n.id IS UNIQUE;
CREATE CONSTRAINT medical_term_node_id IF NOT EXISTS FOR (n:MedicalTerm) REQUIRE n.id IS UNIQUE;

{cleanup}

LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'Patient'
MERGE (n:Patient:PatientEntity {{id: row.id}})
SET n.medkg = true,
    n.layer = row.layer,
    n.node_type = row.node_type,
    n.name = row.name,
    n.patient_id = row.patient_id,
    n.sex = row.sex,
    n.age = row.age,
    n.source = row.source,
    n.preview = row.preview;

LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.node_type = 'InpatientEncounter'
MERGE (n:Encounter:InpatientEncounter:PatientEntity {{id: row.id}})
SET n.medkg = true,
    n.layer = row.layer,
    n.node_type = row.node_type,
    n.name = row.name,
    n.patient_id = row.patient_id,
    n.encounter_id = row.encounter_id,
    n.date = row.date,
    n.source = row.source,
    n.preview = row.preview;

LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.layer = 'case_record'
MERGE (n:ClinicalRecord {{id: row.id}})
SET n.medkg = true,
    n.layer = row.layer,
    n.node_type = row.node_type,
    n.name = row.name,
    n.patient_id = row.patient_id,
    n.encounter_id = row.encounter_id,
    n.source_record_id = row.source_record_id,
    n.source_db = row.source_db,
    n.source_table = row.source_table,
    n.date = row.date,
    n.source = row.source,
    n.preview = row.preview;

MATCH (n:ClinicalRecord {{node_type: 'AdmissionRecord'}}) SET n:AdmissionRecord;
MATCH (n:ClinicalRecord {{node_type: 'FirstCourseRecord'}}) SET n:FirstCourseRecord;
MATCH (n:ClinicalRecord {{node_type: 'RoundRecord'}}) SET n:RoundRecord;
MATCH (n:ClinicalRecord {{node_type: 'ExamReport'}}) SET n:ExamReport;
MATCH (n:ClinicalRecord {{node_type: 'LabReport'}}) SET n:LabReport;

LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
WITH row WHERE row.layer = 'medical_term'
MERGE (n:MedicalTerm {{id: row.id}})
SET n.medkg = true,
    n.layer = row.layer,
    n.node_type = row.node_type,
    n.name = row.name,
    n.source = row.source,
    n.preview = row.preview;

MATCH (n:MedicalTerm {{node_type: 'Disease'}}) SET n:Disease;
MATCH (n:MedicalTerm {{node_type: 'Symptom'}}) SET n:Symptom;
MATCH (n:MedicalTerm {{node_type: 'Drug'}}) SET n:Drug;
MATCH (n:MedicalTerm {{node_type: 'ExamItem'}}) SET n:ExamItem;
MATCH (n:MedicalTerm {{node_type: 'LabItem'}}) SET n:LabItem;

LOAD CSV WITH HEADERS FROM 'file:///patient_encounter_rels.csv' AS row
MATCH (p:Patient {{id: row.start_id}})
MATCH (e:Encounter {{id: row.end_id}})
MERGE (p)-[r:HAS_ENCOUNTER]->(e)
SET r.source = row.source;

LOAD CSV WITH HEADERS FROM 'file:///encounter_record_rels.csv' AS row
MATCH (e:Encounter {{id: row.start_id}})
MATCH (rec:ClinicalRecord {{id: row.end_id}})
MERGE (e)-[r:HAS_RECORD]->(rec)
SET r.source_record_id = row.source_record_id, r.date = row.date, r.source = row.source;

LOAD CSV WITH HEADERS FROM 'file:///record_term_rels.csv' AS row
MATCH (rec:ClinicalRecord {{id: row.start_id}})
MATCH (term:MedicalTerm {{id: row.end_id}})
MERGE (rec)-[r:MENTIONS]->(term)
SET r.date = row.date, r.source = row.source, r.source_record_id = row.source_record_id;

{kg_rel_blocks}

LOAD CSV WITH HEADERS FROM 'file:///term_knowledge_links.csv' AS row
WITH row WHERE row.knowledge_id <> ''
MATCH (m:MedicalTerm {{name: row.medical_term}})
MATCH (k:KnowledgeConcept {{id: row.knowledge_id}})
MERGE (m)-[r:LINKS_TO]->(k)
SET r.source = 'patient_layer_import',
    r.match_alias = row.match_alias,
    r.match_type = row.match_type;

MATCH (n)
WHERE n:PatientEntity OR n:ClinicalRecord OR n:MedicalTerm OR n:KnowledgeConcept
RETURN labels(n) AS labels, count(*) AS count
ORDER BY labels;
"""
    (out_dir / "import_kg.cypher").write_text(cypher, encoding="utf-8")


def docker_import(out_dir: Path, container: str, password: str) -> None:
    for name in [
        "nodes.csv",
        "patient_encounter_rels.csv",
        "encounter_record_rels.csv",
        "record_term_rels.csv",
        "term_term_rels.csv",
        "term_knowledge_links.csv",
        "import_kg.cypher",
    ]:
        subprocess.run(
            ["docker", "cp", str(out_dir / name), f"{container}:/var/lib/neo4j/import/{name}"],
            check=True,
        )
    cypher = (out_dir / "import_kg.cypher").read_text(encoding="utf-8")
    subprocess.run(
        ["docker", "exec", "-i", container, "cypher-shell", "-u", "neo4j", "-p", password],
        input=cypher,
        text=True,
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export patient case KG to Neo4j CSV files.")
    parser.add_argument("--source", choices=["auto", "mysql", "excel"], default=DEFAULT_SOURCE_MODE, help="Record source. auto reads MySQL first, then Excel fallback.")
    parser.add_argument("--sample-dir", default="sample_uploads", help="Directory containing admission/round/exam/lab xlsx files for Excel demo mode.")
    parser.add_argument("--patient-id", default="P001", help="Patient ID.")
    parser.add_argument("--out-dir", default="neo4j_import", help="Output directory for CSV and Cypher files.")
    parser.add_argument("--opencmkg-nodes", default=str(DEFAULT_OPENCMKG_NODE_CSV), help="OpenCMKG node CSV for MedicalTerm links.")
    parser.add_argument("--keep-existing-patient", action="store_true", help="Do not delete existing graph nodes for this patient before MERGE.")
    parser.add_argument("--docker-import", action="store_true", help="Copy generated files into Docker Neo4j and run cypher-shell.")
    parser.add_argument("--container", default="neo4j-medkg")
    parser.add_argument("--password", default="medkg123456")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_dir)
    out_dir = Path(args.out_dir)
    data_content, source_used = load_patient_records(args.source, args.patient_id, sample_dir)
    profile = infer_patient_profile(data_content, args.patient_id, sample_dir if source_used == "excel" else None)
    export_graph(
        data_content=data_content,
        patient_id=args.patient_id,
        out_dir=out_dir,
        profile=profile,
        opencmkg_nodes_path=Path(args.opencmkg_nodes),
        source_label=source_used,
        replace_patient=not args.keep_existing_patient,
    )
    if args.docker_import:
        docker_import(out_dir, args.container, args.password)


if __name__ == "__main__":
    main()
