# -*- coding: utf-8 -*-
"""Lightweight medical KG adapter for the discharge-summary demo.

This module is intentionally small and dependency-free. It does not try to be
a full clinical knowledge graph; it provides the project-facing KG layer:
terminology normalization, query expansion, evidence reranking, and post-
generation consistency checks.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple


ENTITY_ALIASES: Dict[str, Set[str]] = {
    "社区获得性肺炎": {"社区获得性肺炎", "肺炎", "肺部感染", "CAP"},
    "高血压病": {"高血压病", "高血压", "血压升高"},
    "咳嗽": {"咳嗽", "咳"},
    "咳痰": {"咳痰", "黄痰", "痰"},
    "发热": {"发热", "发烧", "体温升高"},
    "胸部CT": {"胸部CT", "肺部CT", "胸部计算机断层扫描", "CT"},
    "血常规": {"血常规"},
    "白细胞计数": {"白细胞计数", "白细胞", "WBC"},
    "中性粒细胞百分比": {"中性粒细胞百分比", "中性粒细胞", "NEUT%"},
    "C反应蛋白": {"C反应蛋白", "CRP"},
    "头孢曲松": {"头孢曲松", "抗感染", "抗生素"},
    "氨溴索": {"氨溴索", "化痰"},
    "氨氯地平": {"氨氯地平", "降压药"},
}


KG_TRIPLES: List[Tuple[str, str, str]] = [
    ("社区获得性肺炎", "has_symptom", "咳嗽"),
    ("社区获得性肺炎", "has_symptom", "咳痰"),
    ("社区获得性肺炎", "has_symptom", "发热"),
    ("社区获得性肺炎", "recommended_exam", "胸部CT"),
    ("社区获得性肺炎", "recommended_lab", "血常规"),
    ("社区获得性肺炎", "recommended_lab", "白细胞计数"),
    ("社区获得性肺炎", "recommended_lab", "C反应蛋白"),
    ("社区获得性肺炎", "treated_by", "头孢曲松"),
    ("社区获得性肺炎", "treated_by", "氨溴索"),
    ("高血压病", "treated_by", "氨氯地平"),
]


DIAGNOSIS_TERMS = {"社区获得性肺炎", "高血压病"}
DRUG_TERMS = {"头孢曲松", "氨溴索", "氨氯地平"}
EXAM_LAB_TERMS = {"胸部CT", "血常规", "白细胞计数", "中性粒细胞百分比", "C反应蛋白"}

SYMPTOM_TERMS = {tail for _head, rel, tail in KG_TRIPLES if rel == "has_symptom"}
ENTITY_TYPES: Dict[str, str] = {}
for _entity in DIAGNOSIS_TERMS:
    ENTITY_TYPES[_entity] = "Disease"
for _entity in SYMPTOM_TERMS:
    ENTITY_TYPES[_entity] = "Symptom"
for _entity in DRUG_TERMS:
    ENTITY_TYPES[_entity] = "Drug"
for _entity in EXAM_LAB_TERMS:
    ENTITY_TYPES[_entity] = "LabItem" if any(token in _entity for token in ["血", "白", "中性", "CRP", "C反应"]) else "ExamItem"


def entity_type(entity: Any) -> str:
    """Return a coarse semantic type for KG visualization and export."""

    canonical = normalize_term(entity)
    return ENTITY_TYPES.get(canonical, "MedicalTerm")

def _norm_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _build_alias_index() -> Dict[str, str]:
    index: Dict[str, str] = {}
    for canonical, aliases in ENTITY_ALIASES.items():
        for alias in aliases:
            index[alias.lower()] = canonical
    return index


ALIAS_INDEX = _build_alias_index()


def normalize_term(term: Any) -> str:
    """Return a canonical KG entity when the term matches an alias."""

    text = _norm_text(term)
    if not text:
        return ""
    return ALIAS_INDEX.get(text.lower(), text)


def extract_entities(text: Any) -> List[str]:
    """Extract known KG entities from free text by alias matching."""

    raw = _norm_text(text)
    raw_lower = raw.lower()
    found: List[str] = []
    for alias, canonical in sorted(ALIAS_INDEX.items(), key=lambda item: len(item[0]), reverse=True):
        if alias and alias in raw_lower and canonical not in found:
            found.append(canonical)
    return found


def _adjacency() -> Dict[str, Set[str]]:
    graph: Dict[str, Set[str]] = defaultdict(set)
    for head, _rel, tail in KG_TRIPLES:
        graph[head].add(tail)
        graph[tail].add(head)
    return graph


KG_ADJ = _adjacency()


def expand_query(query: str, max_terms: int = 8) -> List[str]:
    """Expand a retrieval query with one-hop KG neighbors and aliases."""

    entities = extract_entities(query)
    expanded: List[str] = []
    for entity in entities:
        expanded.append(entity)
        expanded.extend(sorted(KG_ADJ.get(entity, set())))
    if not expanded:
        return [query]

    terms = []
    for term in expanded:
        if term not in terms:
            terms.append(term)
    kg_suffix = " ".join(terms[:max_terms])
    if kg_suffix and kg_suffix not in query:
        return [query, f"{query} {kg_suffix}"]
    return [query]


def expand_queries(queries: Sequence[str]) -> List[str]:
    """Expand a list of queries while preserving order and removing duplicates."""

    output: List[str] = []
    for query in queries:
        for expanded in expand_query(query):
            if expanded not in output:
                output.append(expanded)
    return output


def related_entities_for_query(query: str) -> Set[str]:
    """Return entities that should define the KG-filtered candidate pool."""

    query_entities = set(extract_entities(query))
    related_entities: Set[str] = set(query_entities)
    for entity in query_entities:
        related_entities.update(KG_ADJ.get(entity, set()))
    return related_entities


def text_mentions_any_entity(text: Any, entities: Iterable[str]) -> bool:
    """Whether text contains any entity or alias from the selected entity set."""

    entity_set = set(entities)
    if not entity_set:
        return False
    text_entities = set(extract_entities(text))
    return bool(text_entities & entity_set)


def _record_text(hit: Dict[str, Any]) -> str:
    return " ".join(
        _norm_text(hit.get(key, ""))
        for key in ["title", "source_name", "source_type", "chunk_text", "full_text", "content"]
    )


def rerank_hits(query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Boost retrieved chunks that mention KG entities related to the query."""

    related_entities = related_entities_for_query(query)

    reranked = []
    for hit in hits:
        text_entities = set(extract_entities(_record_text(hit)))
        overlap = len(text_entities & related_entities)
        boosted = dict(hit)
        base_score = float(boosted.get("score", 0.0) or 0.0)
        boosted["kg_entities"] = sorted(text_entities)
        boosted["kg_boost"] = round(overlap * 0.35, 4)
        boosted["score"] = round(base_score + boosted["kg_boost"], 4)
        reranked.append(boosted)

    reranked.sort(key=lambda item: (float(item.get("score", 0.0) or 0.0), item.get("record_time", "")), reverse=True)
    return reranked


def evidence_entities(data_content: Iterable[Dict[str, Any]]) -> Set[str]:
    """Extract KG entities from parsed patient evidence records."""

    entities: Set[str] = set()
    for item in data_content:
        parts = []
        for value in item.values():
            if isinstance(value, dict):
                parts.extend([str(k) for k in value.keys()])
                parts.extend([str(v) for v in value.values()])
            else:
                parts.append(str(value))
        entities.update(extract_entities("\n".join(parts)))
    return entities


def build_case_graph(data_content: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a compact patient-level graph summary for trace/display use."""

    entities = sorted(evidence_entities(data_content))
    edges = []
    entity_set = set(entities)
    for head, rel, tail in KG_TRIPLES:
        if head in entity_set and tail in entity_set:
            edges.append({"head": head, "relation": rel, "tail": tail})
    return {"entities": entities, "edges": edges, "entity_count": len(entities), "edge_count": len(edges)}


def check_summary_consistency(summary: Dict[str, Any], data_content: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Find generated diagnoses/drugs/exams that are unsupported by evidence."""

    supported = evidence_entities(data_content)
    summary_text = "\n".join(str(value or "") for value in summary.values())
    generated = set(extract_entities(summary_text))
    items: List[Dict[str, Any]] = []

    for entity in sorted(generated - supported):
        if entity in DIAGNOSIS_TERMS:
            field = "出院诊断"
            message = f"生成结果提到诊断“{entity}”，但上传病历证据中未直接出现该诊断或其别名。"
            severity = "warning"
        elif entity in DRUG_TERMS:
            field = "诊疗经过/出院医嘱"
            message = f"生成结果提到药物或治疗“{entity}”，但上传病历证据中未找到对应记录。"
            severity = "warning"
        elif entity in EXAM_LAB_TERMS:
            field = "检查/检验结果"
            message = f"生成结果提到检查或检验“{entity}”，但上传病历证据中未找到对应记录。"
            severity = "warning"
        else:
            continue
        items.append(
            {
                "severity": severity,
                "type": "kg_unsupported_entity",
                "field": field,
                "message": message,
                "value_preview": entity,
            }
        )

    return items

