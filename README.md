# 医疗 KG-RAG 出院小结生成系统

本项目面向医疗住院病历材料，构建“数据库 + 知识图谱 + RAG + 多智能体质控”的出院小结生成流程。系统以患者病例证据为生成依据，引入 Neo4j 患者病例图谱和 OpenCMKG 中文医学知识图谱，用于检索增强、证据重排序、字段级解释和生成结果质控。

当前项目仍处于课程/比赛项目阶段：真实医院数据暂不导入，Web demo 使用模拟 Excel 病例；正式架构中，患者原始病历由医院数据库或 MySQL RAG 证据库托管，Neo4j 只保存轻量图谱索引。

## 核心能力

- 上传单患者入院/首次病程、查房、检查、检验 Excel 材料；
- 通过 LangGraph 风格流程生成结构化出院小结；
- 使用 Agent1-4 分别处理档案、诊疗经过、特殊检查、检验结果；
- 通过多轮投票和 Judge Patch 对生成结果进行局部修订；
- 使用 RAG 证据包追溯每个字段的来源；
- 使用 Neo4j 患者图谱增强检索结果；
- 使用 OpenCMKG 医学知识图谱提供疾病、症状、药物、检查等外部知识；
- 前端实时展示时间线、候选证据、投票过程、patch 和终稿。

## 系统结构

项目当前有四类数据/知识底座：

```text
1. MySQL RAG 证据库
   patient_source_records：父记录表，保存完整病例记录和元数据
   patient_evidence_chunks：chunk 向量表，用于正式 RAG 检索

2. Neo4j 图谱索引库
   Patient / Encounter / ClinicalRecord / MedicalTerm / KnowledgeConcept

3. OpenCMKG 医学知识底座
   external/OpenCMKG/triples.txt
   external/OpenCMKG/entities_dict.txt

4. Web Demo 临时证据库
   LocalEvidenceStore，仅用于上传 Excel 后即时演示
```

Neo4j 中的核心链路为：

```text
(Patient)-[:HAS_ENCOUNTER]->(Encounter)
(Encounter)-[:HAS_RECORD]->(ClinicalRecord)
(ClinicalRecord)-[:MENTIONS]->(MedicalTerm)
(MedicalTerm)-[:LINKS_TO]->(KnowledgeConcept)
```

说明：患者事实证据来自病例记录；OpenCMKG 只作为医学知识层参与 query 扩展、图谱召回、重排序和可解释性增强，不直接替代患者证据。

## 主要文件

| 文件 | 作用 |
| --- | --- |
| `demo_app.py` | FastAPI Web demo，处理 Excel 上传、SSE 推流、本地证据检索、前端数据组装 |
| `bishe0615.py` | 多智能体出院小结生成与质控核心流程 |
| `kg_adapter.py` | 轻量医学实体识别、术语归一、query 扩展、RAG 重排序 |
| `neo4j_kg_rag.py` | Neo4j Graph-RAG 查询与检索结果 boost |
| `rebuild_mysql_rag_db.py` | 构建 MySQL RAG 证据库 |
| `import_opencmkg_subgraph.py` | 从 OpenCMKG 抽取肺炎相关医学知识子图并导入 Neo4j |
| `export_neo4j_graph.py` | 从 MySQL/Excel 导出患者病例层图谱并导入 Neo4j |
| `templates/demo_langgraph.html` | Web demo 前端页面 |
| `neo4j_medkg_style.grass` | Neo4j Browser 节点配色样式 |
| `医疗KG-RAG系统架构图.svg` | 系统工作流程架构图 |
| `项目介绍.md` | 详细项目说明 |
| `实验日志.md` | 实验和修改记录 |

## 环境准备

建议使用已有 Python/Conda 环境。至少需要：

```powershell
pip install fastapi uvicorn pandas openpyxl jinja2 openai pymysql neo4j numpy
```

如需运行 LangGraph 完整能力，可额外安装：

```powershell
pip install langgraph
```

LLM/API key 使用环境变量配置：

```powershell
$env:BISHE_API_KEYS="你的API_KEY"
```

如果使用 MySQL RAG 证据库：

```powershell
$env:BISHE_DB_HOST="127.0.0.1"
$env:BISHE_DB_PORT="3306"
$env:BISHE_DB_USER="root"
$env:BISHE_DB_PASSWORD="你的MySQL密码"
$env:BISHE_DB_NAME="bishe"
```

## 启动 Web Demo

进入项目目录：

```powershell
cd "E:\科研\医疗数据知识图谱"
```

启动：

```powershell
python demo_app.py
```

浏览器打开：

```text
http://127.0.0.1:8001/
```

上传材料至少需要四类：

```text
入院/首次病程
查房记录
检查报告
检验报告
```

样例文件位于：

```text
sample_uploads/
```

## 启动 Neo4j

本地 Docker 示例：

```powershell
docker run -d `
  --name neo4j-medkg `
  -p 7475:7474 `
  -p 7688:7687 `
  -e NEO4J_AUTH=neo4j/medkg123456 `
  neo4j:5.26-community
```

Neo4j Browser：

```text
http://localhost:7475
```

账号：

```text
neo4j / medkg123456
```

## 导入 OpenCMKG 医学知识层

OpenCMKG 数据应位于：

```text
external/OpenCMKG/triples.txt
external/OpenCMKG/entities_dict.txt
```

导入肺炎相关 2-hop 临床子图：

```powershell
python import_opencmkg_subgraph.py --hops 2 --max-triples 8000 --docker-import
```

该脚本不会全量导入 OpenCMKG，而是抽取与当前肺炎病例 demo 相关的临床子图，避免图谱过大和噪声过多。

## 导入患者病例图谱

默认优先从 MySQL `patient_source_records` 读取，失败时回退到 Excel demo：

```powershell
python export_neo4j_graph.py --source auto --patient-id P001 --docker-import
```

强制使用 Excel demo：

```powershell
python export_neo4j_graph.py --source excel --patient-id P001 --docker-import
```

强制使用 MySQL：

```powershell
python export_neo4j_graph.py --source mysql --patient-id P001 --docker-import
```

MySQL 模式下：

```text
ClinicalRecord.source_record_id = patient_source_records.id
ClinicalRecord.source_db = bishe
ClinicalRecord.source_table = patient_source_records
```

也就是说，Neo4j 不保存完整原始病历，而是通过 `source_record_id` 回指 MySQL/医院数据库中的原始记录。

## Neo4j 查看图谱

查看患者病例链路：

```cypher
MATCH path = (p:Patient)-[:HAS_ENCOUNTER]->(e:Encounter)-[:HAS_RECORD]->(r:ClinicalRecord)-[:MENTIONS]->(m:MedicalTerm)
RETURN path
LIMIT 50;
```

查看病例医学实体与 OpenCMKG 的连接：

```cypher
MATCH path = (m:MedicalTerm)-[:LINKS_TO]->(k:KnowledgeConcept)
RETURN path
LIMIT 50;
```

查看节点统计：

```cypher
MATCH (n)
RETURN labels(n) AS labels, count(n) AS count
ORDER BY labels;
```

建议在 Neo4j Browser 中运行：

```cypher
:style
```

然后导入或粘贴 `neo4j_medkg_style.grass`，以获得更清晰的节点颜色区分。

## 构建 MySQL RAG 证据库

正式批处理流程可用 `rebuild_mysql_rag_db.py` 从整合 JSON 构建 MySQL RAG 证据库：

```powershell
python rebuild_mysql_rag_db.py --input "最终整合数据.json" --patient-workers 1 --embedding-workers 1
```

建库后会生成：

```text
patient_source_records
patient_evidence_chunks
```

注意：该脚本会重建相关表，请确认数据库内容可以覆盖后再执行。

## KG-RAG 体现在哪里

当前系统不是把 RAG 完全替换成知识图谱，而是采用 Hybrid KG-RAG：

```text
Local/MySQL RAG：负责从患者病例中找事实证据
Neo4j 患者图谱：负责根据实体关系召回相关病例记录
OpenCMKG：负责提供疾病-症状-检查-药物等医学知识扩展
kg_adapter：负责 query expansion、实体识别和重排序
Agent/Judge：负责生成、投票、局部修订和解释
```

患者证据优先级始终高于外部医学知识。外部知识用于辅助检索和解释，不直接生成患者事实。

## 常见问题

### 1. `jinja2 must be installed`

安装：

```powershell
pip install jinja2
```

### 2. `缺少 openai 包`

安装：

```powershell
pip install openai
```

### 3. Neo4j 端口被占用

检查已有容器：

```powershell
docker ps
```

如果已有 `neo4j-medkg`，直接打开 `http://localhost:7475` 即可。

### 4. `export_neo4j_graph.py --source auto` 回退到 Excel

通常是 MySQL 没启动、账号密码未设置，或 `patient_source_records` 中没有该患者。配置环境变量后可用：

```powershell
python export_neo4j_graph.py --source mysql --patient-id P001 --docker-import
```

### 5. 患者图谱会不会过大

Neo4j 只保存轻量图谱索引：

```text
Patient / Encounter / ClinicalRecord 元数据
MedicalTerm 实体
MENTIONS / LINKS_TO 等关系
source_record_id 回指原始记录
```

不长期保存完整病历原文、RAG 临时召回结果和 Agent 中间草稿。完整病历仍由 MySQL/医院数据库托管。

## 项目文档

- `项目介绍.md`：系统详细说明；
- `实验日志.md`：每次修改和验证记录；
- `知识图谱模块项目报告.md`：知识图谱模块报告；
- `医疗KG-RAG系统架构图.svg`：工作流程架构图。

