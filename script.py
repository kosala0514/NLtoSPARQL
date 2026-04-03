"""Semantic NL → SPARQL pipeline (hybrid ontology + data-shape + Llama)

This version is designed to solve the exact class of issue you hit with FFMC:
- map the user term to an ontology property
- resolve the owning class from ontology domains / data shapes
- discover a usable graph path from repository samples
- bind temporal constraints to the actual KG shape
- only then generate SPARQL

It keeps the LLM in the loop, but the LLM is no longer the source of truth for graph structure.
Instead, the LLM is used as a fallback planner / repair assistant.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from rdflib import Graph, OWL, RDF, RDFS, URIRef
from SPARQLWrapper import JSON, SPARQLWrapper


# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------
GRAPHDB_BASE_URL = os.getenv("GRAPHDB_BASE_URL", "http://localhost:7202")
GRAPHDB_REPOSITORIES = {
    "tabular": os.getenv("GRAPHDB_REPO_TABULAR", "repo_tabular"),
    "image": os.getenv("GRAPHDB_REPO_IMAGE", "repo_images"),
    "audio": os.getenv("GRAPHDB_REPO_AUDIO", "repo_audio"),
}
ONTOLOGY_TTL = os.getenv("ONTOLOGY_TTL", "ffonto.ttl")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

MAX_REPAIR_ROUNDS = int(os.getenv("MAX_REPAIR_ROUNDS", "2"))
TOP_K_SCHEMA_TERMS = int(os.getenv("TOP_K_SCHEMA_TERMS", "80"))
TOP_K_SHAPE_TERMS = int(os.getenv("TOP_K_SHAPE_TERMS", "24"))

DEFAULT_PREFIXES = {
    "rdf": str(RDF),
    "rdfs": str(RDFS),
    "owl": str(OWL),
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}

KG_SHAPES = {
    "tabular": """
PREFIX ffonto: <http://example.org/ffonto#>
PREFIX schema1: <https://schema.org/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

TABULAR DATA SHAPE 1 (Measurements like Temperature, Wind, Humidity):
?obs a ffonto:WeatherObservation ;
     ffonto:hasTemporalExtent ?te ;
     ffonto:hasSpatialExtent/ffonto:hasSite ?site ;
     ffonto:hasResult ?res .
?te ffonto:hasDate "YYYY-MM-DD"^^xsd:date .
?res ffonto:observedProperty ffonto:temperature ; # or windSpeed, humidity
     schema1:value ?value .

TABULAR DATA SHAPE 2 (Fire Indices like FFMC, DC, DMC, ISI, BUI):
?obs a ffonto:WeatherObservation ;
     ffonto:hasTemporalExtent/ffonto:hasDate "YYYY-MM-DD"^^xsd:date ;
     ffonto:hasWeatherObservation ?record .
?record a ffonto:FireWeatherRecord ;
        ffonto:FFMC ?ffmc ;
        ffonto:DC ?dc ;
        ffonto:ISI ?isi .
""",
    "image": """
PREFIX ffonto: <http://example.org/ffonto#>

IMAGE DATA SHAPE (Detections, Models, Captions, Events):
?obs a ffonto:ImageObservation ;
     ffonto:isObservationOf ?event ;
     ffonto:hasAnnotation ?anno ;
     ffonto:hasResult ?result .

?event a ffonto:ForestFire .

?anno a ffonto:TextAnnotation ;
      ffonto:text ?captionText . # Captions describing the image

?result a ffonto:DetectionResult ;
        ffonto:labelType ?label ; # e.g., "smoke", "fire"
        ffonto:labelConfidence ?conf ;
        ffonto:modelName ?model .
""",
    "audio": """
PREFIX ffonto: <http://example.org/ffonto#>

AUDIO DATA SHAPE:
?obs a ffonto:AudioObservation ;
     ffonto:hasResult ?result ;
     ffonto:modelName ?obsModel .

?result a ffonto:DetectionResult ;
        ffonto:labelType ?labelType ;
        ffonto:rawLabel ?rawLabel ; # e.g., "explosion", "rattle"
        ffonto:labelConfidence ?conf ;
        ffonto:modelName ?model .
"""
}

# -----------------------------------------------------------------------------
# DATA STRUCTURES
# -----------------------------------------------------------------------------
@dataclass
class SchemaIndex:
    prefixes: Dict[str, str]
    classes: List[str]
    properties: List[str]
    labels: Dict[str, str] = field(default_factory=dict)
    comments: Dict[str, str] = field(default_factory=dict)
    domains: Dict[str, List[str]] = field(default_factory=dict)
    ranges: Dict[str, List[str]] = field(default_factory=dict)
    subclasses: Dict[str, List[str]] = field(default_factory=dict)
    subproperties: Dict[str, List[str]] = field(default_factory=dict)
    parents: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class ShapeIndex:
    top_predicates: List[Tuple[str, int]] = field(default_factory=list)
    top_classes: List[Tuple[str, int]] = field(default_factory=list)
    literal_predicates: List[Tuple[str, int]] = field(default_factory=list)
    date_predicates: List[Tuple[str, int]] = field(default_factory=list)
    sample_edges: List[Tuple[str, str, str]] = field(default_factory=list)


@dataclass
class SemanticPlan:
    question: str
    intent: str = "lookup"
    repo_key: str = "tabular"  # Add this to track the target modality
    target_property: Optional[str] = None
    target_class: Optional[str] = None
    root_class: Optional[str] = None
    date_value: Optional[str] = None
    spatial_value: Optional[str] = None
    date_predicate: Optional[str] = None
    date_node_path: Optional[Tuple[str, str]] = None  
    link_predicate: Optional[str] = None
    value_var: str = "?value"
    explanation: str = ""
    path_hints: List[str] = field(default_factory=list)


@dataclass
class GeneratedQuery:
    sparql: str
    explanation: str
    plan: SemanticPlan
    used_strategy: str = ""


# -----------------------------------------------------------------------------
# UTILITIES
# -----------------------------------------------------------------------------
def load_ontology(ttl_path: str) -> Graph:
    g = Graph()
    g.parse(ttl_path, format="turtle")
    return g


def qname_or_uri(g: Graph, uri: str) -> str:
    try:
        return g.namespace_manager.normalizeUri(uri)
    except Exception:
        return uri


def local_name(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[1]
    if "/" in uri:
        return uri.rstrip("/").rsplit("/", 1)[1]
    return uri


def short_text(s: Optional[str]) -> str:
    return (s or "").strip()


def safe_json_loads(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}

def parse_date_value(q: str) -> Optional[str]:
    # Handles 2012-06-01, 2012/6/1, and 2012.6.1
    m = re.search(r"(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})", q)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return None

# def parse_date_value(text: str) -> Optional[str]:
#     """Normalize 2012/6/5, 2012-6-5, 2012-06-05 -> 2012-06-05."""
#     m = re.search(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", text)
#     if not m:
#         return None
#     try:
#         y, mth, d = map(int, m.groups())
#         return f"{y:04d}-{mth:02d}-{d:02d}"
#     except Exception:
#         return None

def extract_spatial_value(q: str) -> Optional[str]:
    # Looks for "in X region" or "at X"
    m = re.search(r"\b(?:in|at)\s+([a-zA-Z\-]+(?:\s+region)?)\b", q, flags=re.I)
    if m:
        return m.group(1).strip()
    return None

def is_question_temporal(question: str) -> bool:
    q = question.lower()
    return bool(re.search(r"\b(on|at|date|day|when|time|during)\b", q) or parse_date_value(q))

def format_used_prefixes(all_prefixes: dict, query_body: str) -> str:
    """
    Only returns PREFIX statements for namespaces actually used in the query body.
    """
    used_prefix_lines = []
    
    # We always want standard RDF/RDFS/OWL just in case, but you can be strict too.
    for prefix, uri in all_prefixes.items():
        # Check if the prefix is explicitly used in the query body (e.g., "ffonto:")
        if f"{prefix}:" in query_body or prefix in ["rdf", "rdfs", "xsd", "owl"]:
            used_prefix_lines.append(f"PREFIX {prefix}: <{uri}>")
            
    return "\n".join(used_prefix_lines) 

def format_prefix_block(prefixes: Dict[str, str]) -> str:
    lines = []
    for pfx, ns in sorted(prefixes.items()):
        if pfx == "xml":
            continue
        lines.append(f"PREFIX {pfx}: <{ns}>")
    return "\n".join(lines)


# -----------------------------------------------------------------------------
# SCHEMA EXTRACTION
# -----------------------------------------------------------------------------
def extract_schema(g: Graph) -> SchemaIndex:
    prefixes = {k: str(v) for k, v in g.namespace_manager.namespaces() if k}
    for pfx, ns in DEFAULT_PREFIXES.items():
        prefixes.setdefault(pfx, ns)

    classes: set[str] = set()
    properties: set[str] = set()
    labels: Dict[str, str] = {}
    comments: Dict[str, str] = {}
    domains: Dict[str, List[str]] = {}
    ranges: Dict[str, List[str]] = {}
    subclasses: Dict[str, List[str]] = {}
    subproperties: Dict[str, List[str]] = {}
    parents: Dict[str, List[str]] = {}

    def add_map(m: Dict[str, List[str]], k: str, v: str) -> None:
        m.setdefault(k, [])
        if v not in m[k]:
            m[k].append(v)

    for s, _, _ in g.triples((None, RDF.type, OWL.Class)):
        classes.add(qname_or_uri(g, str(s)))
    for s, _, _ in g.triples((None, RDF.type, OWL.ObjectProperty)):
        properties.add(qname_or_uri(g, str(s)))
    for s, _, _ in g.triples((None, RDF.type, OWL.DatatypeProperty)):
        properties.add(qname_or_uri(g, str(s)))
    for s, _, _ in g.triples((None, RDF.type, RDF.Property)):
        properties.add(qname_or_uri(g, str(s)))

    for s, _, o in g.triples((None, RDFS.label, None)):
        labels[qname_or_uri(g, str(s))] = str(o)
    for s, _, o in g.triples((None, RDFS.comment, None)):
        comments[qname_or_uri(g, str(s))] = str(o)

    for s, _, o in g.triples((None, RDFS.domain, None)):
        add_map(domains, qname_or_uri(g, str(s)), qname_or_uri(g, str(o)))
    for s, _, o in g.triples((None, RDFS.range, None)):
        add_map(ranges, qname_or_uri(g, str(s)), qname_or_uri(g, str(o)))
    for s, _, o in g.triples((None, RDFS.subClassOf, None)):
        add_map(subclasses, qname_or_uri(g, str(s)), qname_or_uri(g, str(o)))
        add_map(parents, qname_or_uri(g, str(o)), qname_or_uri(g, str(s)))
    for s, _, o in g.triples((None, RDFS.subPropertyOf, None)):
        add_map(subproperties, qname_or_uri(g, str(s)), qname_or_uri(g, str(o)))

    return SchemaIndex(
        prefixes=prefixes,
        classes=sorted(classes),
        properties=sorted(properties),
        labels=labels,
        comments=comments,
        domains=domains,
        ranges=ranges,
        subclasses=subclasses,
        subproperties=subproperties,
        parents=parents,
    )


def schema_terms_text(schema: SchemaIndex, limit: int = TOP_K_SCHEMA_TERMS) -> str:
    lines: List[str] = ["PREFIXES:"]
    for pfx, ns in sorted(schema.prefixes.items()):
        if pfx == "xml":
            continue
        lines.append(f"PREFIX {pfx}: <{ns}>")

    lines.append("")
    lines.append("CLASSES:")
    for c in schema.classes[:limit]:
        desc = schema.labels.get(c) or schema.comments.get(c) or ""
        lines.append(f"- {c}" + (f"  # {desc}" if desc else ""))

    lines.append("")
    lines.append("PROPERTIES:")
    for p in schema.properties[:limit]:
        desc = schema.labels.get(p) or schema.comments.get(p) or ""
        lines.append(f"- {p}" + (f"  # {desc}" if desc else ""))

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# SHAPE SAMPLING FROM GRAPHDB
# -----------------------------------------------------------------------------
def endpoint(repo_name: str) -> str:
    return f"{GRAPHDB_BASE_URL}/repositories/{repo_name}"


def run_sparql(repo_name: str, sparql: str) -> dict:
    client = SPARQLWrapper(endpoint(repo_name))
    client.setQuery(sparql)
    client.setReturnFormat(JSON)
    return client.query().convert()


def sparql_bindings(result: dict) -> List[dict]:
    return result.get("results", {}).get("bindings", []) if isinstance(result, dict) else []


def cell(binding: dict, var: str) -> str:
    return str(binding.get(var, {}).get("value", ""))


def sample_repo_shapes(repo_name: str, limit: int = TOP_K_SHAPE_TERMS) -> ShapeIndex:
    queries = {
        "predicates": f"""
            SELECT ?p (COUNT(*) AS ?n)
            WHERE {{ ?s ?p ?o }}
            GROUP BY ?p
            ORDER BY DESC(?n)
            LIMIT {limit}
        """,
        "classes": f"""
            SELECT ?type (COUNT(*) AS ?n)
            WHERE {{ ?s a ?type }}
            GROUP BY ?type
            ORDER BY DESC(?n)
            LIMIT {limit}
        """,
        "literals": f"""
            SELECT ?p (COUNT(*) AS ?n)
            WHERE {{ ?s ?p ?o . FILTER(isLiteral(?o)) }}
            GROUP BY ?p
            ORDER BY DESC(?n)
            LIMIT {limit}
        """,
        "dates": f"""
            PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
            SELECT ?p (COUNT(*) AS ?n)
            WHERE {{
              ?s ?p ?o .
              FILTER(isLiteral(?o))
              FILTER(datatype(?o) IN (xsd:date, xsd:dateTime, xsd:dateTimeStamp))
            }}
            GROUP BY ?p
            ORDER BY DESC(?n)
            LIMIT {limit}
        """,
        "samples": f"""
            SELECT ?s ?p ?o
            WHERE {{ ?s ?p ?o }}
            LIMIT {min(limit, 12)}
        """,
    }

    shape = ShapeIndex()
    try:
        res = run_sparql(repo_name, queries["predicates"])
        shape.top_predicates = [(cell(b, "p"), int(float(cell(b, "n") or 0))) for b in sparql_bindings(res)]
    except Exception:
        pass
    try:
        res = run_sparql(repo_name, queries["classes"])
        shape.top_classes = [(cell(b, "type"), int(float(cell(b, "n") or 0))) for b in sparql_bindings(res)]
    except Exception:
        pass
    try:
        res = run_sparql(repo_name, queries["literals"])
        shape.literal_predicates = [(cell(b, "p"), int(float(cell(b, "n") or 0))) for b in sparql_bindings(res)]
    except Exception:
        pass
    try:
        res = run_sparql(repo_name, queries["dates"])
        shape.date_predicates = [(cell(b, "p"), int(float(cell(b, "n") or 0))) for b in sparql_bindings(res)]
    except Exception:
        pass
    try:
        res = run_sparql(repo_name, queries["samples"])
        shape.sample_edges = [(cell(b, "s"), cell(b, "p"), cell(b, "o")) for b in sparql_bindings(res)]
    except Exception:
        pass
    return shape


def shape_text(shape: ShapeIndex, limit: int = 12) -> str:
    lines: List[str] = []
    if shape.top_predicates:
        lines.append("TOP PREDICATES:")
        for p, n in shape.top_predicates[:limit]:
            lines.append(f"- {p} ({n})")
        lines.append("")
    if shape.literal_predicates:
        lines.append("PREDICATES WITH LITERALS:")
        for p, n in shape.literal_predicates[:limit]:
            lines.append(f"- {p} ({n})")
        lines.append("")
    if shape.date_predicates:
        lines.append("DATE/TIME PREDICATES:")
        for p, n in shape.date_predicates[:limit]:
            lines.append(f"- {p} ({n})")
        lines.append("")
    if shape.top_classes:
        lines.append("TOP CLASSES:")
        for c, n in shape.top_classes[:limit]:
            lines.append(f"- {c} ({n})")
        lines.append("")
    if shape.sample_edges:
        lines.append("SAMPLE EDGES:")
        for s, p, o in shape.sample_edges[:limit]:
            lines.append(f"- {s} {p} {o}")
    return "\n".join(lines).strip()


# -----------------------------------------------------------------------------
# TERM RESOLUTION
# -----------------------------------------------------------------------------
def all_terms(schema: SchemaIndex) -> List[Tuple[str, str]]:
    terms: List[Tuple[str, str]] = []
    for uri in schema.classes + schema.properties:
        label = schema.labels.get(uri) or local_name(uri)
        terms.append((uri, label))
    return terms


def fuzzy_match_term(question: str, schema: SchemaIndex, want: str = "property") -> Optional[str]:
    """Best-effort lexical match of a question to an ontology URI.

    want:
      - property
      - class
    """
    q = question.lower()
    candidates = schema.properties if want == "property" else schema.classes
    scored: List[Tuple[int, str]] = []
    for uri in candidates:
        label = (schema.labels.get(uri) or local_name(uri)).lower()
        score = 0
        if label and label in q:
            score += 10 + len(label)
        if local_name(uri).lower() in q:
            score += 8 + len(local_name(uri))
        for token in re.split(r"[^a-z0-9]+", label):
            if token and token in q:
                score += 2
        if score:
            scored.append((score, uri))
    scored.sort(reverse=True)
    return scored[0][1] if scored else None


def candidates_from_property(schema: SchemaIndex, prop_uri: str) -> List[str]:
    # Prefer the most specific domain classes if known.
    doms = schema.domains.get(prop_uri, [])
    if not doms:
        return []
    return doms

def detect_modality(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["image", "picture", "photo", "camera", "visual", "vision"]):
        return "image"
    if any(w in q for w in ["audio", "sound", "noise", "hear", "listen", "microphone"]):
        return "audio"
    return "tabular" # Default to weather/tabular

def candidate_root_classes(question: str, schema: SchemaIndex) -> List[str]:
    q = question.lower()
    roots: List[str] = []

    priority_terms = [
        ("WeatherObservation", ["weather observation", "weather", "meteorological", "observation"]),
        ("ImageObservation", ["image", "picture", "photo", "camera", "visual"]),
        ("AudioObservation", ["audio", "sound", "noise", "listen", "microphone"]),
        ("Observation", ["observation", "record"]),
        ("FireEvent", ["fire event", "incident", "fire"]),
    ]
    for class_local, triggers in priority_terms:
        for uri in schema.classes:
            if local_name(uri).lower() == class_local.lower():
                if any(t in q for t in triggers):
                    roots.append(uri)
                    break

    # Add ontology classes lexically mentioned in the question.
    for uri in schema.classes:
        label = (schema.labels.get(uri) or local_name(uri)).lower()
        if label and label in q and uri not in roots:
            roots.append(uri)

    return roots

# -----------------------------------------------------------------------------
# LLM HELPERS (LLAMA / OLLAMA)
# -----------------------------------------------------------------------------
def ollama_chat(messages: List[Dict[str, str]], model: str = OLLAMA_MODEL, temperature: float = 0.0) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "options": {"temperature": temperature},
        "stream": False,
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"].strip()


def llm_parse_question(question: str, schema_text_value: str, shape_text_value: str) -> dict:
    system = (
        "You are a semantic parser for SPARQL generation. Return strict JSON only. "
        "Do not write SPARQL. Extract ontology terms and the user intent."
    )
    user = f"""
Question:
{question}

Ontology/schema:
{schema_text_value}

Repository shapes:
{shape_text_value}

Return JSON with keys:
- intent: lookup | temporal_measurement | aggregation_count | aggregation_average | ranking
- repo_key: tabular | image | audio
- target_property: ontology URI or null
- target_class: ontology URI or null
- root_class: ontology URI or null
- date_value: YYYY-MM-DD or null
- explanation: one sentence
""".strip()
    raw = ollama_chat([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0)
    return safe_json_loads(raw)


def llm_repair_plan(question: str, plan: SemanticPlan, error: str, schema_text_value: str, shape_text_value: str) -> dict:
    system = (
        "You are a semantic engineer fixing a failed query plan. Return strict JSON only. "
        "You may adjust ontology term assignments, but do not hallucinate unsupported terms."
    )
    user = f"""
Question:
{question}

Current plan:
{json.dumps(plan.__dict__, indent=2, ensure_ascii=False)}

Failure:
{error}

Ontology/schema:
{schema_text_value}

Repository shapes:
{shape_text_value}

Return JSON with keys:
- intent
- target_property
- target_class
- root_class
- date_value
- explanation
- path_hints: list[str]
""".strip()
    raw = ollama_chat([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0)
    return safe_json_loads(raw)


# -----------------------------------------------------------------------------
# SPARQL BUILDING BLOCKS
# -----------------------------------------------------------------------------
def get_qname(schema: SchemaIndex, uri: Optional[str]) -> Optional[str]:
    if not uri:
        return None
    if uri.startswith("http://") or uri.startswith("https://"):
        for pfx, ns in schema.prefixes.items():
            if uri.startswith(ns):
                return f"{pfx}:{uri[len(ns):]}"
    return uri


def add_prefixes(schema: SchemaIndex, sparql: str) -> str:
    if re.match(r"\s*PREFIX\s", sparql, flags=re.I):
        return sparql
    return format_prefix_block(schema.prefixes) + "\n\n" + sparql


# -----------------------------------------------------------------------------
# SEMANTIC PLANNING
# -----------------------------------------------------------------------------
def build_initial_plan(question: str, schema: SchemaIndex, repo_name: str) -> SemanticPlan:
    q = question.strip().lower()
    q_lower = q.lower()
    plan = SemanticPlan(question=q)

    plan.repo_key = detect_modality(q)
    plan.date_value = parse_date_value(q)

    # 1. DYNAMIC LEXICAL MATCHING (Ontology-Driven)
    # Search through all properties defined in the schema for exact label matches.
    # This completely eliminates the need for hardcoded lists like ["ffmc", "dmc", ...].
    found_prop_uri = None
    for prop_uri in schema.properties:
        # Build a list of candidate labels: local name, rdfs:label, etc.
        # Ensure your schema parsing captures skos:altLabel / rdfs:label in schema.labels
        labels = [local_name(prop_uri).lower()]
        if hasattr(schema, 'labels') and schema.labels.get(prop_uri):
            labels.append(str(schema.labels[prop_uri]).lower())
        
        # Match against exact word boundaries in the question
        for label in set(labels):
            if label and re.search(rf"\b{re.escape(label)}\b", q_lower):
                plan.target_property = prop_uri
                found_prop_uri = prop_uri
                break
        if found_prop_uri:
            break

    # Fallback to fuzzy match if no direct label match is found
    if not plan.target_property:
        plan.target_property = fuzzy_match_term(q, schema, want="property")

    # 2. HIERARCHY-BASED CLASS INFERENCE
    # Lock in the target class strictly based on the target property's domain (rdfs:domain)
    # rather than doing an independent lexical search.
    if plan.target_property:
        doms = candidates_from_property(schema, plan.target_property)
        if doms:
            plan.target_class = doms[0]

    # Fallback to lexical class match if domain inference yields nothing
    if not plan.target_class:
        plan.target_class = fuzzy_match_term(q, schema, want="class")

    plan.root_class = None

    # 3. INTENT DETECTION
    if plan.date_value:
        plan.intent = "temporal_measurement"
    elif re.search(r"\b(count|how many|number of)\b", q, flags=re.I):
        plan.intent = "aggregation_count"
    elif re.search(r"\b(avg|average|mean)\b", q, flags=re.I):
        plan.intent = "aggregation_average"
    elif re.search(r"\b(top|highest|largest|most)\b", q, flags=re.I):
        plan.intent = "ranking"
    else:
        plan.intent = "lookup"

    # 4. ROOT CLASS INFERENCE
    # First attempt: Lexical cues from the question via your dedicated function
    roots = candidate_root_classes(q, schema)
    if roots:
        plan.root_class = roots[0]

    # Second attempt: Ontology-driven fallback for measurement models
    # If the intent is temporal but we failed to find a root (e.g. WeatherObservation),
    # grab an Observation root from the schema since measurements are bound to Observations.
    if plan.intent == "temporal_measurement" and not plan.root_class:
        target_root = {
            "tabular": "weatherobservation",
            "image": "imageobservation",
            "audio": "audioobservation"
        }.get(plan.repo_key, "weatherobservation")
        for uri in schema.classes:
            if local_name(uri).lower() == target_root:
                plan.root_class = uri
                break

    plan.explanation = "Initial semantic plan built dynamically from ontology hierarchy, labels, and domains."
    return plan


def discover_best_link_predicate(repo_name: str, schema: SchemaIndex, root_class: str, target_class: str) -> Tuple[Optional[str], List[str]]:
    """Find the predicate that actually connects a root instance to a target-class instance in the repository.

    This is data-shape grounded and protects us from ontology/data mismatches.
    """
    qroot = get_qname(schema, root_class)
    qtarget = get_qname(schema, target_class)
    if not qroot or not qtarget:
        return None, []

    sparql = f"""
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    SELECT ?p (COUNT(*) AS ?n)
    WHERE {{
      ?root a {qroot} ;
            ?p ?target .
      ?target a {qtarget} .
      FILTER(?p != rdf:type)
    }}
    GROUP BY ?p
    ORDER BY DESC(?n)
    LIMIT 10
    """
    try:
        res = run_sparql(repo_name, sparql)
        rows = sparql_bindings(res)
        preds = [(cell(r, "p"), int(float(cell(r, "n") or 0))) for r in rows]
        preds = [(p, n) for p, n in preds if p]
        if preds:
            hints = [p for p, _ in preds]
            return preds[0][0], hints
    except Exception:
        pass
    return None, []


def discover_date_path(repo_name: str, schema: SchemaIndex, root_class: str) -> Tuple[Optional[str], Optional[Tuple[str, str]], List[str]]:
    """Find the date binding pattern.

    Returns:
      direct date predicate if found, or
      (temporal_predicate, literal_predicate) if a two-hop path is found.
    """
    qroot = get_qname(schema, root_class)
    if not qroot:
        return None, None, []

    # 1) direct typed date literal on the root class
    direct = f"""
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
    SELECT ?p (COUNT(*) AS ?n)
    WHERE {{
      ?root a {qroot} ;
            ?p ?date .
      FILTER(isLiteral(?date))
      FILTER(datatype(?date) IN (xsd:date, xsd:dateTime, xsd:dateTimeStamp))
    }}
    GROUP BY ?p
    ORDER BY DESC(?n)
    LIMIT 10
    """
    try:
        res = run_sparql(repo_name, direct)
        rows = sparql_bindings(res)
        preds = [(cell(r, "p"), int(float(cell(r, "n") or 0))) for r in rows if cell(r, "p")]
        if preds:
            return preds[0][0], None, [p for p, _ in preds]
    except Exception:
        pass

    # 2) two-hop temporal node with a literal date
    two_hop = f"""
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
    SELECT ?p1 ?p2 (COUNT(*) AS ?n)
    WHERE {{
      ?root a {qroot} ;
            ?p1 ?te .
      ?te ?p2 ?date .
      FILTER(isLiteral(?date))
      FILTER(datatype(?date) IN (xsd:date, xsd:dateTime, xsd:dateTimeStamp))
    }}
    GROUP BY ?p1 ?p2
    ORDER BY DESC(?n)
    LIMIT 20
    """
    try:
        res = run_sparql(repo_name, two_hop)
        rows = sparql_bindings(res)
        pairs = [((cell(r, "p1"), cell(r, "p2")), int(float(cell(r, "n") or 0))) for r in rows if cell(r, "p1") and cell(r, "p2")]
        if pairs:
            return None, pairs[0][0], [f"{a} -> {b}" for (a, b), _ in pairs]
    except Exception:
        pass

    return None, None, []

def generate_sparql_with_llm(question: str, modality: str) -> str:
    # 1. Get the exact graph shape for the current modality
    schema_context = KG_SHAPES.get(modality, KG_SHAPES["tabular"])
    
    # 2. Add specific instructions for tricky edge cases
    instructions = """
    CRITICAL RULES:
    1. Output ONLY valid SPARQL. No markdown, no explanations, no text before or after.
    2. If asked about text/captions (e.g., 'firefighters', 'windy', 'crown fires'), use: FILTER(CONTAINS(LCASE(?captionText), "keyword")).
    3. If asked 'Are there...', use an ASK query or SELECT ?obs WHERE {...} LIMIT 1.
    4. If asked 'Do multiple images share this event?', use SELECT ?event (COUNT(?obs) AS ?imgCount) WHERE {...} GROUP BY ?event HAVING(COUNT(?obs) > 1).
    5. Handle dates carefully: "2012/08/27" -> "2012-08-27"^^xsd:date.
    6. For locations (e.g., 'Bejaia region'): FILTER(CONTAINS(LCASE(STR(?site)), "bejaia")).
    """

    prompt = f"""
    You are an expert Semantic Knowledge Graph Engineer.
    Write a SPARQL query to answer the user's question based strictly on the provided graph shape.

    MODALITY: {modality}
    
    GRAPH SHAPE TO USE:
    {schema_context}

    {instructions}

    USER QUESTION: {question}
    SPARQL QUERY:
    """

    # Call your Ollama/LLM endpoint
    raw_response = ollama_chat([{"role": "user", "content": prompt}], temperature=0)
    
    # Clean up response to ensure it's just SPARQL (strip markdown blocks if LLM ignores rules)
    sparql = raw_response.strip()
    if sparql.startswith("```sparql"):
        sparql = sparql[9:]
    if sparql.endswith("```"):
        sparql = sparql[:-3]
        
    return sparql.strip()

def build_semantic_query(schema: SchemaIndex, plan: SemanticPlan) -> str:
    root = get_qname(schema, plan.root_class)
    target_class = get_qname(schema, plan.target_class)
    prop = get_qname(schema, plan.target_property)
    date_val = plan.date_value

    if not root:
        if plan.repo_key == "image":
            root = "ffonto:ImageObservation"
        elif plan.repo_key == "audio":
            root = "ffonto:AudioObservation"
        else:
            root = "ffonto:WeatherObservation"

    query_body = ""

    # IMAGE / AUDIO Modality Shapes
    if plan.repo_key in ["image", "audio"]:
        filter_clause = f'FILTER(CONTAINS(STR(?labelType), "{local_name(prop)}"))' if prop else ''
        query_body = f"""SELECT ?obs ?labelType ?confidence WHERE {{
  ?obs a {root} ;
       ffonto:hasResult ?result .
  ?result a ffonto:DetectionResult ;
          ffonto:labelType ?labelType ;
          ffonto:labelConfidence ?confidence .
  {filter_clause}
}} LIMIT 25"""

    # TABULAR Modality Shapes
    elif plan.intent == "temporal_measurement" and prop and date_val:
        if plan.link_predicate and plan.date_node_path:
            p1, p2 = plan.date_node_path
            query_body = f"""SELECT ?value WHERE {{
  ?obs a {root} ;
       {get_qname(schema, p1) or p1} ?te ;
       {get_qname(schema, plan.link_predicate) or plan.link_predicate} ?record .
  ?te {get_qname(schema, p2) or p2} "{date_val}"^^xsd:date .
  ?record {prop} ?value .
}}"""

        elif plan.link_predicate:
            query_body = f"""SELECT ?value WHERE {{
  ?obs a {root} ;
       ffonto:hasTemporalExtent ?te ;
       {get_qname(schema, plan.link_predicate) or plan.link_predicate} ?record .
  ?te ffonto:hasDate "{date_val}"^^xsd:date .
  ?record {prop} ?value .
}}"""
        
        else:
            # Fallback for generic measurement results based on tabular KG
            query_body = f"""SELECT ?value ?unit WHERE {{
  ?obs a {root} ;
       ffonto:hasTemporalExtent ?te ;
       ffonto:hasResult ?res .
  ?te ffonto:hasDate "{date_val}"^^xsd:date .
  ?res ffonto:observedProperty {prop} ;
       schema1:value ?value .
  OPTIONAL {{ ?res schema1:unitText ?unit }}
}}"""

    # Generic Tabular fallback
    elif prop:
        query_body = f"""SELECT ?value WHERE {{
  ?record a {target_class or 'ffonto:FireWeatherRecord'} ;
          {prop} ?value .
}}"""

    else:
        query_body = f"""SELECT ?s ?p ?o WHERE {{
  ?s ?p ?o .
}} LIMIT 25"""

    # Dynamically inject only the required prefixes
    prefixes = format_used_prefixes(schema.prefixes, query_body)
    
    # Ensure schema1 is present if used in the fallback tabular template
    if "schema1:" in query_body and "PREFIX schema1:" not in prefixes:
        prefixes += "\nPREFIX schema1: <https://schema.org/>"

    return f"{prefixes}\n{query_body}".strip()

# -----------------------------------------------------------------------------
# VALIDATION / REPAIR
# -----------------------------------------------------------------------------
def validate_sparql_syntax(sparql: str) -> Optional[str]:
    s = sparql.strip()
    if not s:
        return "Empty SPARQL query"
    if not re.search(r"\bSELECT\b|\bASK\b|\bCONSTRUCT\b|\bDESCRIBE\b", s, flags=re.I):
        return "Not a SPARQL query"
    if s.count("{") != s.count("}"):
        return "Unbalanced braces"
    return None


def validate_semantics(sparql: str, schema: SchemaIndex, plan: SemanticPlan) -> Optional[str]:
    # Basic guardrails for the specific failure class you had.
    if plan.target_property:
        prop_local = local_name(plan.target_property)
        # Common mistake: property appears in FILTER comparison or as object.
        if re.search(rf"FILTER\s*\(.*\b{re.escape(prop_local)}\b.*\)", sparql, flags=re.I | re.S):
            return f"Property {prop_local} used inside FILTER instead of predicate position"
        if not re.search(rf"\b{re.escape(prop_local)}\b\s+\?\w+", sparql) and not re.search(rf"\?\w+\s+\b{re.escape(prop_local)}\b\s+\?\w+", sparql):
            return f"Target property {prop_local} is missing from predicate position"

    if plan.date_value and "xsd:date" not in sparql and "hasDate" not in sparql:
        return "Temporal constraint not bound to an xsd:date or hasDate pattern"

    return None


def repair_with_llm(question: str, bad_sparql: str, error: str, schema_text_value: str, shape_text_value: str, plan: SemanticPlan) -> SemanticPlan:
    system = (
        "You are a semantic engineer repairing a plan for SPARQL generation. "
        "Return strict JSON only. Preserve ontology-grounded terms."
    )
    user = f"""
Question:
{question}

Current plan:
{json.dumps(plan.__dict__, indent=2, ensure_ascii=False)}

Failed SPARQL:
{bad_sparql}

Error:
{error}

Ontology/schema:
{schema_text_value}

Repository shapes:
{shape_text_value}

Return JSON with keys:
- intent
- target_property
- target_class
- root_class
- date_value
- explanation
- path_hints
""".strip()
    raw = ollama_chat([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0)
    data = safe_json_loads(raw)
    if not data:
        return plan

    plan.intent = data.get("intent", plan.intent)
    plan.target_property = data.get("target_property", plan.target_property)
    plan.target_class = data.get("target_class", plan.target_class)
    plan.root_class = data.get("root_class", plan.root_class)
    plan.date_value = data.get("date_value", plan.date_value)
    plan.explanation = data.get("explanation", plan.explanation)
    plan.path_hints = data.get("path_hints") or plan.path_hints
    return plan


# -----------------------------------------------------------------------------
# MAIN ANSWERING PIPELINE
# -----------------------------------------------------------------------------
def answer_question(question: str) -> Dict[str, Any]:
    ontology = load_ontology(ONTOLOGY_TTL)
    schema = extract_schema(ontology)
    schema_text_value = schema_terms_text(schema)

    # 1. Dynamically route to the correct repository early on
    repo_key = detect_modality(question)
    repo_name = GRAPHDB_REPOSITORIES.get(repo_key, "repo_tabular")
    
    # Rest of your pipeline stays exactly the same, but now it references the correct repo
    shape = sample_repo_shapes(repo_name)
    shape_text_value = shape_text(shape)

    # 1) parse the question semantically
    plan = build_initial_plan(question, schema, repo_name)
    plan.repo_key = repo_key # Force the plan to adopt the detected repo

    # 2) let LLM refine only the semantic plan
    try:
        llm_plan = llm_parse_question(question, schema_text_value, shape_text_value)
        if llm_plan:
            # allow LLM to override repository if it's more confident
            if "repo_key" in llm_plan and llm_plan["repo_key"] in GRAPHDB_REPOSITORIES:
                plan.repo_key = llm_plan["repo_key"]
                repo_key = plan.repo_key
                repo_name = GRAPHDB_REPOSITORIES[repo_key]
            
            plan.intent = llm_plan.get("intent", plan.intent) or plan.intent
            plan.target_property = llm_plan.get("target_property", plan.target_property) or plan.target_property
            plan.target_class = llm_plan.get("target_class", plan.target_class) or plan.target_class
            plan.root_class = llm_plan.get("root_class", plan.root_class) or plan.root_class
            plan.date_value = llm_plan.get("date_value", plan.date_value) or plan.date_value
            plan.explanation = llm_plan.get("explanation", plan.explanation) or plan.explanation
    except Exception:
        # Deterministic fallback stays in control.
        pass

    # 3) infer ontology/data path anchors
    if not plan.target_property:
        plan.target_property = fuzzy_match_term(question, schema, want="property")

    if plan.target_property and not plan.target_class:
        doms = candidates_from_property(schema, plan.target_property)
        if doms:
            plan.target_class = doms[0]

    if not plan.root_class:
        roots = candidate_root_classes(question, schema)
        if roots:
            plan.root_class = roots[0]

    # Specialize for temporal measurement
    if plan.intent == "temporal_measurement":
        if not plan.date_value:
            plan.date_value = parse_date_value(question)
        if not plan.root_class:
            target_root = {
                "tabular": "weatherobservation",
                "image": "imageobservation",
                "audio": "audioobservation"
            }.get(plan.repo_key, "weatherobservation")
            
            for c in schema.classes:
                if local_name(c).lower() == target_root:
                    plan.root_class = c
                    break

    # 4) discover the actual data-grounded link from root class to target owner class
    if plan.root_class and plan.target_class:
        link_pred, hints = discover_best_link_predicate(repo_name, schema, plan.root_class, plan.target_class)
        plan.link_predicate = link_pred or plan.link_predicate
        plan.path_hints.extend([h for h in hints if h not in plan.path_hints])

    # 5) discover the date path
    if plan.root_class and plan.intent == "temporal_measurement":
        direct_date_pred, two_hop_path, hints = discover_date_path(repo_name, schema, plan.root_class)
        plan.path_hints.extend([h for h in hints if h not in plan.path_hints])
        if direct_date_pred:
            plan.date_predicate = direct_date_pred
        elif two_hop_path:
            plan.date_node_path = two_hop_path

    # 6) build query with deterministic templates
    sparql = build_semantic_query(schema, plan)
    sparql = add_prefixes(schema, sparql)

    # 7) validate and repair if needed
    semantic_error = validate_semantics(sparql, schema, plan)
    syntax_error = validate_sparql_syntax(sparql)
    if semantic_error or syntax_error:
        err = semantic_error or syntax_error or "Unknown semantic error"
        try:
            plan = repair_with_llm(question, sparql, err, schema_text_value, shape_text_value, plan)
            # Re-discover links if LLM altered the plan.
            if plan.root_class and plan.target_class and not plan.link_predicate:
                link_pred, hints = discover_best_link_predicate(repo_name, schema, plan.root_class, plan.target_class)
                plan.link_predicate = link_pred or plan.link_predicate
                plan.path_hints.extend([h for h in hints if h not in plan.path_hints])
            sparql = add_prefixes(schema, build_semantic_query(schema, plan))
        except Exception:
            pass

    # 8) Execute with semantic repair loop if empty / error
    last_error: Optional[str] = None
    results: Optional[dict] = None
    current_sparql = sparql
    for round_idx in range(MAX_REPAIR_ROUNDS + 1):
        try:
            results = run_sparql(repo_name, current_sparql)
            bindings = sparql_bindings(results)
            if bindings:
                return {
                    "repo_key": repo_key,
                    "repo_name": repo_name,
                    "question": question,
                    "plan": plan.__dict__,
                    "sparql": current_sparql,
                    "results": results,
                    "used_strategy": "deterministic_semantic_template",
                }

            last_error = "Query returned no rows"
            if round_idx < MAX_REPAIR_ROUNDS:
                # Try to improve the plan with LLM, but keep constraints.
                plan = repair_with_llm(question, current_sparql, last_error, schema_text_value, shape_text_value, plan)
                if plan.root_class and plan.target_class:
                    link_pred, hints = discover_best_link_predicate(repo_name, schema, plan.root_class, plan.target_class)
                    plan.link_predicate = link_pred or plan.link_predicate
                    plan.path_hints.extend([h for h in hints if h not in plan.path_hints])
                current_sparql = add_prefixes(schema, build_semantic_query(schema, plan))
                continue
            break
        except Exception as e:
            last_error = str(e)
            if round_idx < MAX_REPAIR_ROUNDS:
                try:
                    plan = repair_with_llm(question, current_sparql, last_error, schema_text_value, shape_text_value, plan)
                    if plan.root_class and plan.target_class:
                        link_pred, hints = discover_best_link_predicate(repo_name, schema, plan.root_class, plan.target_class)
                        plan.link_predicate = link_pred or plan.link_predicate
                        plan.path_hints.extend([h for h in hints if h not in plan.path_hints])
                    current_sparql = add_prefixes(schema, build_semantic_query(schema, plan))
                    continue
                except Exception:
                    break
            break

    out = {
        "repo_name": repo_name,
        "question": question,
        "used_strategy": "LLM Schema-Augmented Generation"
    }

    # 2. Generate SPARQL directly via LLM
    try:
        sparql_query = generate_sparql_with_llm(question, repo_key)
        out["sparql"] = sparql_query
    except Exception as e:
        out["error"] = f"Failed to generate query: {str(e)}"
        return out

    # 3. Execute SPARQL
    try:
        results = run_sparql(repo_name, sparql_query)
        out["results"] = results
    except Exception as e:
        out["error"] = f"GraphDB execution failed: {str(e)}"

    return out

# -----------------------------------------------------------------------------
# RESULT PRINTING
# -----------------------------------------------------------------------------
def pretty_print_results(results: dict) -> None:
    if not results:
        print("No results.")
        return
    if "boolean" in results:
        print(results["boolean"])
        return
    bindings = sparql_bindings(results)
    if not bindings:
        print("No rows returned.")
        return
    vars_ = list(bindings[0].keys())
    print("\t".join(vars_))
    for row in bindings:
        print("\t".join(row.get(v, {}).get("value", "") for v in vars_))


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main() -> None:
    print("NL → SPARQL pipeline (hybrid semantic planner) ready")
    print(f"Ontology: {ONTOLOGY_TTL}")
    print(f"GraphDB: {GRAPHDB_BASE_URL}")
    print(f"Repos: {GRAPHDB_REPOSITORIES}")
    print(f"LLM: {OLLAMA_MODEL}")

    while True:
        try:
            question = input("\nAsk a question (or 'exit'): ").strip()
        except EOFError:
            break

        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        out = answer_question(question)

        print("\n--- ROUTE ---")
        print(out.get("repo_name", ""))

        print("\n--- SPARQL ---")
        print(out.get("sparql", ""))

        print("\n--- PLAN ---")
        plan = out.get("plan", {})
        print(json.dumps(plan, indent=2, ensure_ascii=False))

        print("\n--- EXPLANATION ---")
        print(out.get("used_strategy", ""))
        if out.get("error"):
            print(f"Error: {out['error']}")

        print("\n--- RESULTS ---")
        if "results" in out:
            pretty_print_results(out["results"])
        else:
            print(out.get("error", "No result"))


if __name__ == "__main__":
    main()
