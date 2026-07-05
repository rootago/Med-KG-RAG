# -*- coding: utf-8 -*-
"""Build and import an OpenCMKG medical knowledge subgraph.

This script does not import the whole OpenCMKG graph by default. It extracts a
small disease-centered subgraph for the discharge-summary demo, writes Neo4j CSV
files and a Cypher import script, then optionally imports them into Docker Neo4j.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import kg_adapter


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_TRIPLES = PROJECT_DIR / "external" / "OpenCMKG" / "triples.txt"
DEFAULT_OUT_DIR = PROJECT_DIR / "neo4j_opencmkg_import"
DEFAULT_SEEDS = [
    "肺炎",
    "社区获得性肺炎",
    "肺部感染",
    "咳嗽",
    "咳痰",
    "发热",
    "胸部CT",
    "胸部CT检查",
    "血常规",
    "白细胞计数",
    "C反应蛋白",
    "抗感染",
    "头孢曲松",
    "氨溴索",
]


CLINICAL_RELATIONS = {
    "department_belong_department",
    "disease_acompany_disease",
    "disease_belong_department",
    "disease_common_drug",
    "disease_has_symptom",
    "disease_need_check",
    "disease_need_treatment",
    "disease_recommand_drug",
    "SameAs",
}


REL_TYPE_MAP = {
    "department_belong_department": "DEPARTMENT_BELONG_DEPARTMENT",
    "disease_acompany_disease": "DISEASE_ACOMPANY_DISEASE",
    "disease_belong_department": "DISEASE_BELONG_DEPARTMENT",
    "disease_common_drug": "DISEASE_COMMON_DRUG",
    "disease_has_symptom": "DISEASE_HAS_SYMPTOM",
    "disease_need_check": "DISEASE_NEED_CHECK",
    "disease_need_treatment": "DISEASE_NEED_TREATMENT",
    "disease_recommand_drug": "DISEASE_RECOMMAND_DRUG",
    "SameAs": "SAME_AS",
}


def _node_id(name: str) -> str:
    safe = re.sub(r"\s+", "_", name.strip())
    return f"opencmkg:{safe}"


def _read_triples(path: Path) -> List[Tuple[str, str, str]]:
    triples: List[Tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            parts = [part.strip() for part in line.rstrip("\n").split(",", 2)]
            if len(parts) != 3 or not all(parts):
                continue
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def _seed_entities(triples: Iterable[Tuple[str, str, str]], seeds: Iterable[str]) -> Set[str]:
    seed_terms = {seed.strip() for seed in seeds if seed.strip()}
    found: Set[str] = set()
    for head, _rel, tail in triples:
        for entity in [head, tail]:
            if entity in seed_terms or any(seed in entity for seed in seed_terms):
                found.add(entity)
    return found | seed_terms


def _expand_subgraph(
    triples: List[Tuple[str, str, str]],
    seeds: Iterable[str],
    hops: int,
    max_triples: int,
) -> List[Tuple[str, str, str]]:
    frontier = _seed_entities(triples, seeds)
    selected: List[Tuple[str, str, str]] = []
    selected_set = set()
    seen_entities = set(frontier)

    for _hop in range(max(1, hops)):
        next_frontier: Set[str] = set()
        for triple in triples:
            head, _rel, tail = triple
            if _rel not in CLINICAL_RELATIONS:
                continue
            if head in frontier or tail in frontier:
                if triple not in selected_set:
                    selected.append(triple)
                    selected_set.add(triple)
                    if len(selected) >= max_triples:
                        return selected
                if head not in seen_entities:
                    next_frontier.add(head)
                if tail not in seen_entities:
                    next_frontier.add(tail)
        seen_entities.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break
    return selected


def _entity_type(name: str, rels_as_head: Set[str], rels_as_tail: Set[str]) -> str:
    if any(rel.startswith("disease_") for rel in rels_as_head):
        return "DiseaseKnowledge"
    if "disease_has_symptom" in rels_as_tail:
        return "SymptomKnowledge"
    if "disease_need_check" in rels_as_tail:
        return "CheckKnowledge"
    if "disease_recommand_drug" in rels_as_tail or "disease_common_drug" in rels_as_tail:
        return "DrugKnowledge"
    if "disease_need_treatment" in rels_as_tail:
        return "TreatmentKnowledge"
    if "disease_belong_department" in rels_as_tail or "department_belong_department" in rels_as_tail:
        return "DepartmentKnowledge"
    return "KnowledgeConcept"


def _write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def build_import_files(triples_path: Path, out_dir: Path, seeds: List[str], hops: int, max_triples: int) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    triples = _read_triples(triples_path)
    selected = _expand_subgraph(triples, seeds, hops=hops, max_triples=max_triples)

    rels_as_head: Dict[str, Set[str]] = defaultdict(set)
    rels_as_tail: Dict[str, Set[str]] = defaultdict(set)
    entities: Set[str] = set()
    for head, rel, tail in selected:
        entities.update([head, tail])
        rels_as_head[head].add(rel)
        rels_as_tail[tail].add(rel)

    nodes = [
        {
            "id": _node_id(name),
            "name": name,
            "concept_type": _entity_type(name, rels_as_head[name], rels_as_tail[name]),
            "source": "OpenCMKG",
        }
        for name in sorted(entities)
    ]
    rel_rows = [
        {
            "start_id": _node_id(head),
            "end_id": _node_id(tail),
            "relation": rel,
            "rel_type": REL_TYPE_MAP.get(rel, "KNOWLEDGE_REL"),
            "source": "OpenCMKG",
        }
        for head, rel, tail in selected
    ]

    aliases = set()
    for canonical, names in kg_adapter.ENTITY_ALIASES.items():
        for alias in names | {canonical}:
            aliases.add((canonical, alias))
    link_rows = []
    entity_names = {row["name"] for row in nodes}
    for canonical, alias in sorted(aliases):
        exact_matches = [name for name in entity_names if name == alias or name == canonical]
        fuzzy_matches = []
        # Fuzzy linking is only used for concrete tests/drugs/symptoms. Broad disease
        # aliases such as "肺炎" would otherwise connect to many unrelated pneumonias.
        if canonical not in kg_adapter.DIAGNOSIS_TERMS and len(alias) >= 3:
            fuzzy_matches = [name for name in entity_names if name not in exact_matches and (alias in name or name in alias)]
        for name in (exact_matches + fuzzy_matches)[:8]:
            link_rows.append(
                {
                    "medical_term": canonical,
                    "knowledge_id": _node_id(name),
                    "knowledge_name": name,
                    "match_alias": alias,
                }
            )

    _write_csv(out_dir / "opencmkg_nodes.csv", ["id", "name", "concept_type", "source"], nodes)
    _write_csv(out_dir / "opencmkg_rels.csv", ["start_id", "end_id", "relation", "rel_type", "source"], rel_rows)
    _write_csv(out_dir / "opencmkg_links.csv", ["medical_term", "knowledge_id", "knowledge_name", "match_alias"], link_rows)

    rel_types = sorted({row["rel_type"] for row in rel_rows})
    rel_blocks = []
    for rel_type in rel_types:
        rel_blocks.append(
            f"""
LOAD CSV WITH HEADERS FROM 'file:///opencmkg_rels.csv' AS row
WITH row WHERE row.rel_type = '{rel_type}'
MATCH (h:KnowledgeConcept {{id: row.start_id}})
MATCH (t:KnowledgeConcept {{id: row.end_id}})
MERGE (h)-[r:{rel_type}]->(t)
SET r.source = row.source, r.original_relation = row.relation;
""".strip()
        )

    cypher = f"""// Import OpenCMKG disease-centered medical knowledge subgraph.
// Generated by import_opencmkg_subgraph.py.

MATCH (n:KnowledgeConcept)
WHERE n.source = 'OpenCMKG'
DETACH DELETE n;

LOAD CSV WITH HEADERS FROM 'file:///opencmkg_nodes.csv' AS row
MERGE (n:KnowledgeConcept {{id: row.id}})
SET n.medkg = true,
    n.source = row.source,
    n.name = row.name,
    n.concept_type = row.concept_type;

MATCH (n:KnowledgeConcept {{concept_type: 'DiseaseKnowledge'}}) SET n:DiseaseKnowledge;
MATCH (n:KnowledgeConcept {{concept_type: 'SymptomKnowledge'}}) SET n:SymptomKnowledge;
MATCH (n:KnowledgeConcept {{concept_type: 'CheckKnowledge'}}) SET n:CheckKnowledge;
MATCH (n:KnowledgeConcept {{concept_type: 'DrugKnowledge'}}) SET n:DrugKnowledge;
MATCH (n:KnowledgeConcept {{concept_type: 'TreatmentKnowledge'}}) SET n:TreatmentKnowledge;
MATCH (n:KnowledgeConcept {{concept_type: 'DepartmentKnowledge'}}) SET n:DepartmentKnowledge;

{chr(10).join(rel_blocks)}

LOAD CSV WITH HEADERS FROM 'file:///opencmkg_links.csv' AS row
MATCH (m:MedicalTerm {{name: row.medical_term}})
MATCH (k:KnowledgeConcept {{id: row.knowledge_id}})
MERGE (m)-[r:LINKS_TO]->(k)
SET r.source = 'OpenCMKG', r.match_alias = row.match_alias;

MATCH (n:KnowledgeConcept)
WHERE n.source = 'OpenCMKG'
RETURN n.concept_type AS concept_type, count(*) AS count
ORDER BY concept_type;
"""
    (out_dir / "import_opencmkg.cypher").write_text(cypher, encoding="utf-8")

    return {
        "total_triples": len(triples),
        "selected_triples": len(selected),
        "nodes": len(nodes),
        "links": len(link_rows),
    }


def docker_import(out_dir: Path, container: str, password: str) -> None:
    for name in ["opencmkg_nodes.csv", "opencmkg_rels.csv", "opencmkg_links.csv", "import_opencmkg.cypher"]:
        subprocess.run(
            ["docker", "cp", str(out_dir / name), f"{container}:/var/lib/neo4j/import/{name}"],
            check=True,
        )
    cypher = (out_dir / "import_opencmkg.cypher").read_text(encoding="utf-8")
    subprocess.run(
        ["docker", "exec", "-i", container, "cypher-shell", "-u", "neo4j", "-p", password],
        input=cypher,
        text=True,
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import an OpenCMKG subgraph into Neo4j.")
    parser.add_argument("--triples", default=str(DEFAULT_TRIPLES))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--max-triples", type=int, default=8000)
    parser.add_argument("--seed", action="append", default=[], help="Seed term. Can be repeated.")
    parser.add_argument("--docker-import", action="store_true")
    parser.add_argument("--container", default="neo4j-medkg")
    parser.add_argument("--password", default="medkg123456")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = args.seed or DEFAULT_SEEDS
    stats = build_import_files(
        triples_path=Path(args.triples),
        out_dir=Path(args.out_dir),
        seeds=seeds,
        hops=args.hops,
        max_triples=args.max_triples,
    )
    print(stats)
    if args.docker_import:
        docker_import(Path(args.out_dir), args.container, args.password)


if __name__ == "__main__":
    main()

