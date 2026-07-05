# -*- coding: utf-8 -*-
"""Optional Neo4j-backed retrieval helpers for hybrid KG-RAG.

The web demo can run without Neo4j. When the neo4j Python driver and a running
database are available, this module lets the retrieval step ask the graph which
clinical records are connected to query-related medical terms.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Iterable, List

import kg_adapter

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover - optional dependency
    GraphDatabase = None


DEFAULT_URI = "bolt://localhost:7688"
DEFAULT_USER = "neo4j"
DEFAULT_PASSWORD = "medkg123456"


def is_available() -> bool:
    return GraphDatabase is not None


def _settings() -> Dict[str, str]:
    return {
        "uri": os.environ.get("MEDKG_NEO4J_URI", DEFAULT_URI),
        "user": os.environ.get("MEDKG_NEO4J_USER", DEFAULT_USER),
        "password": os.environ.get("MEDKG_NEO4J_PASSWORD", DEFAULT_PASSWORD),
    }


def related_record_ids(patient_id: str, query: str, limit: int = 12) -> Dict[str, Any]:
    """Return graph-related records for a patient/query.

    The function uses query entities and their one-hop KG neighbors, then asks
    Neo4j for records that mention those terms. It returns source_record_id-like
    values such as ``local-3`` so the local/Vector RAG layer can boost matching
    evidence chunks without storing full clinical text in the graph.
    """

    if GraphDatabase is None:
        return {"enabled": False, "reason": "neo4j driver is not installed", "records": []}

    query_entities = set(kg_adapter.related_entities_for_query(query))
    if not query_entities:
        query_entities = set(kg_adapter.extract_entities(query))
    if not query_entities:
        return {"enabled": True, "reason": "no query entities", "records": []}

    settings = _settings()
    cypher = """
    MATCH (p:Patient)
    WHERE p.patient_id = $patient_id OR p.name = $patient_id
    MATCH (p)-[:HAS_ENCOUNTER|HAS_RECORD*1..2]->(r:ClinicalRecord)-[:MENTIONS]->(m:MedicalTerm)
    WHERE m.name IN $entities
    WITH r, collect(DISTINCT m.name) AS matched_terms
    RETURN r.id AS record_id,
           r.source_record_id AS source_record_id,
           r.name AS title,
           r.date AS record_time,
           r.source AS source,
           r.node_type AS record_type,
           r.preview AS preview,
           matched_terms
    ORDER BY size(matched_terms) DESC, r.date DESC
    LIMIT $limit
    """

    try:
        driver = GraphDatabase.driver(settings["uri"], auth=(settings["user"], settings["password"]))
        with driver.session() as session:
            rows = session.run(
                cypher,
                patient_id=patient_id,
                entities=sorted(query_entities),
                limit=int(limit),
            )
            records: List[Dict[str, Any]] = []
            for row in rows:
                record = dict(row)
                graph_id = str(record.get("record_id") or "")
                if not record.get("source_record_id"):
                    record["source_record_id"] = graph_id.replace(f"record:{patient_id}:", "local-")
                records.append(record)
        driver.close()
        return {
            "enabled": True,
            "reason": "",
            "query_entities": sorted(query_entities),
            "records": records,
            "record_ids": [item["source_record_id"] for item in records if item.get("source_record_id")],
        }
    except Exception as exc:
        return {"enabled": False, "reason": str(exc), "records": []}


def boost_hits_with_graph_records(
    hits: Iterable[Dict[str, Any]],
    graph_record_ids: Iterable[str],
    boost: float = 0.6,
) -> List[Dict[str, Any]]:
    """Boost RAG hits whose source record was selected by Neo4j."""

    record_id_set = {str(record_id) for record_id in (graph_record_ids or [])}
    output: List[Dict[str, Any]] = []
    for hit in hits:
        item = dict(hit)
        source_record_id = str(item.get("source_record_id") or "")
        graph_boost = boost if source_record_id in record_id_set else 0.0
        item["graph_boost"] = round(graph_boost, 4)
        item["graph_selected"] = bool(graph_boost)
        item["score"] = round(float(item.get("score", 0.0) or 0.0) + graph_boost, 4)
        output.append(item)
    output.sort(key=lambda row: (float(row.get("score", 0.0) or 0.0), row.get("record_time", "")), reverse=True)
    return output
