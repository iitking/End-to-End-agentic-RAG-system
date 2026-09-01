import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import networkx as nx
from app.core.config import get_settings
from app.core.logging import logger


class KnowledgeGraphStore:
    """Manages an in-memory & disk-persisted entity-relationship Knowledge Graph for GraphRAG multi-hop traversal."""

    def __init__(self, persist_path: Optional[str] = None):
        settings = get_settings()
        self.persist_file = (
            Path(persist_path)
            if persist_path
            else Path(settings.processed_data_path) / "knowledge_graph.json"
        )
        self.persist_file.parent.mkdir(parents=True, exist_ok=True)
        self.graph = nx.MultiDiGraph()
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if self.persist_file.exists() and self.persist_file.stat().st_size > 0:
            try:
                with open(self.persist_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    nodes = data.get("nodes", [])
                    edges = data.get("edges", [])
                    for node in nodes:
                        self.graph.add_node(
                            node["id"],
                            type=node.get("type", "concept"),
                            source_doc=node.get("source_doc", ""),
                        )
                    for edge in edges:
                        self.graph.add_edge(
                            edge["source"],
                            edge["target"],
                            relation=edge.get("relation", "RELATED_TO"),
                            source_doc=edge.get("source_doc", ""),
                            evidence=edge.get("evidence", ""),
                        )
                logger.info(
                    "Loaded Knowledge Graph: %d nodes, %d edges from '%s'",
                    self.graph.number_of_nodes(),
                    self.graph.number_of_edges(),
                    self.persist_file,
                )
            except Exception as e:
                logger.error("Failed to load Knowledge Graph from disk: %s", e)

    def _save_to_disk(self) -> None:
        try:
            nodes = [
                {"id": n, **self.graph.nodes[n]}
                for n in self.graph.nodes
            ]
            edges = [
                {
                    "source": u,
                    "target": v,
                    "relation": data.get("relation", "RELATED_TO"),
                    "source_doc": data.get("source_doc", ""),
                    "evidence": data.get("evidence", ""),
                }
                for u, v, data in self.graph.edges(data=True)
            ]
            with open(self.persist_file, "w", encoding="utf-8") as f:
                json.dump({"nodes": nodes, "edges": edges}, f, indent=2)
        except Exception as e:
            logger.error("Failed to save Knowledge Graph to disk: %s", e)

    def add_node(self, name: str, entity_type: str = "concept", source_doc: str = "") -> None:
        norm_name = name.strip()
        if not norm_name:
            return
        if not self.graph.has_node(norm_name):
            self.graph.add_node(norm_name, type=entity_type, source_doc=source_doc)

    def add_relation(
        self,
        source: str,
        relation: str,
        target: str,
        source_doc: str = "",
        evidence: str = "",
    ) -> None:
        s = source.strip()
        t = target.strip()
        r = relation.strip().upper()
        if not s or not t:
            return

        self.add_node(s, source_doc=source_doc)
        self.add_node(t, source_doc=source_doc)
        self.graph.add_edge(s, t, relation=r, source_doc=source_doc, evidence=evidence)

    def traverse(self, entity: str, hops: int = 2) -> List[Dict[str, Any]]:
        """Traverses graph up to specified hops from given entity, returning reachable triples."""
        norm_entity = entity.strip()
        # Case-insensitive search for node matching
        matched_node = None
        for n in self.graph.nodes:
            if n.lower() == norm_entity.lower():
                matched_node = n
                break

        if not matched_node:
            # Fuzzy partial search
            for n in self.graph.nodes:
                if norm_entity.lower() in n.lower() or n.lower() in norm_entity.lower():
                    matched_node = n
                    break

        if not matched_node:
            return []

        visited_edges: List[Dict[str, Any]] = []
        visited_nodes: Set[str] = {matched_node}
        current_layer: Set[str] = {matched_node}

        for _ in range(hops):
            next_layer: Set[str] = set()
            for node in current_layer:
                # Outgoing edges
                for _, neighbor, data in self.graph.out_edges(node, data=True):
                    edge_dict = {
                        "source": node,
                        "relation": data.get("relation", "RELATED_TO"),
                        "target": neighbor,
                        "evidence": data.get("evidence", ""),
                        "source_doc": data.get("source_doc", ""),
                    }
                    if edge_dict not in visited_edges:
                        visited_edges.append(edge_dict)
                    if neighbor not in visited_nodes:
                        visited_nodes.add(neighbor)
                        next_layer.add(neighbor)

                # Incoming edges
                for neighbor, _, data in self.graph.in_edges(node, data=True):
                    edge_dict = {
                        "source": neighbor,
                        "relation": data.get("relation", "RELATED_TO"),
                        "target": node,
                        "evidence": data.get("evidence", ""),
                        "source_doc": data.get("source_doc", ""),
                    }
                    if edge_dict not in visited_edges:
                        visited_edges.append(edge_dict)
                    if neighbor not in visited_nodes:
                        visited_nodes.add(neighbor)
                        next_layer.add(neighbor)

            current_layer = next_layer
            if not current_layer:
                break

        return visited_edges

    def extract_from_text(self, text: str, source_doc: str = "") -> int:
        """Extracts known technical and architectural entity triples from document text."""
        added = 0
        patterns = [
            # Pattern: <Entity> must be/is rotated every <Time>
            (r"(?i)(IAM\s+(?:user\s+)?access\s+keys?|database\s+credentials?|OAuth\s+tokens?)\s+(?:must\s+be\s+automatically\s+)?(?:rotated|expire)\s+(?:every|within)?\s+([0-9]+\s+[a-zA-Z]+)", "ROTATED_EVERY"),
            # Pattern: <Entity> requires/enforces <Policy/Protocol>
            (r"(?i)(synchronous\s+communication|backend\s+microservices?|inter-service\s+communication)\s+(?:must\s+use|enforces?|requires?)\s+([a-zA-Z0-9\/\s]+(?:gRPC|HTTP\/2|Kafka|Protocol\s+Buffers))", "USES_PROTOCOL"),
            # Pattern: <Entity> SLA: <Target>
            (r"(?i)(Severity\s+1\s+\(?P1\)?|Severity\s+2\s+\(?P2\)?|Severity\s+3\s+\(?P3\)?)\s+(?:Response\s+SLA|Resolution\s+Target)[:\-]?\s+([0-9]+\s+[a-zA-Z]+)", "HAS_SLA"),
            # Pattern: <Entity> wait duration/threshold <Value>
            (r"(?i)(Circuit\s+Breaker)\s+(?:Trip\s+Threshold|Wait\s+Duration|threshold)[:\-]?\s+([0-9%]+(?:\s+[a-zA-Z]+)?)", "HAS_THRESHOLD"),
            # Pattern: <Entity> replication factor <Num>
            (r"(?i)(Kafka\s+topics?)\s+(?:must\s+be\s+provisioned\s+with\s+)?(?:replication\s+factor\s+of)\s+([0-9]+)", "REPLICATION_FACTOR"),
            # Pattern: <Entity> encryption <Type>
            (r"(?i)(object\s+storage\s+buckets?|S3\s+buckets?|EBS\s+volumes?)\s+(?:must\s+enforce|encryption)[:\-]?\s+([a-zA-Z0-9\-\s]+(?:SSE-KMS|KMS|TLS\s+1\.3))", "ENFORCES_ENCRYPTION"),
            # Pattern: Post-mortem within <Time>
            (r"(?i)(blameless\s+post-mortem|retrospective\s+review)\s+(?:must\s+be\s+drafted|must\s+take\s+place)\s+within\s+([0-9]+\s+hours)", "COMPLETED_WITHIN"),
            # Pattern: Service communicates with Service using Protocol
            (r"(?i)([a-zA-Z0-9_\s]+)\s+communicates\s+with\s+([a-zA-Z0-9_\s]+)", "COMMUNICATES_WITH"),
            # Pattern: Service depends on Component
            (r"(?i)([a-zA-Z0-9_\s]+)\s+depends\s+on\s+([a-zA-Z0-9_\s]+)", "DEPENDS_ON"),
        ]

        for pat, rel in patterns:
            for match in re.finditer(pat, text):
                src = match.group(1).strip()
                dst = match.group(2).strip()
                # Clean matched values
                src = re.sub(r"^[^\w]+|[^\w]+$", "", src)
                dst = re.sub(r"^[^\w]+|[^\w]+$", "", dst)
                if src and dst and len(src) > 2 and len(dst) > 1:
                    evidence = text[max(0, match.start() - 20) : min(len(text), match.end() + 20)].strip()
                    self.add_relation(src, rel, dst, source_doc=source_doc, evidence=evidence)
                    added += 1

        if added > 0:
            self._save_to_disk()
            logger.info("Extracted %d entity relations from '%s'", added, source_doc)
        return added

    def extract_and_add_relations(self, text: str, doc_id: str = "") -> List[Dict[str, Any]]:
        """Convenience method to extract relations and return triples."""
        self.extract_from_text(text, source_doc=doc_id)
        # Return all edges matching source_doc
        matched = []
        for u, v, data in self.graph.edges(data=True):
            if data.get("source_doc") == doc_id or not doc_id:
                matched.append({
                    "source": u,
                    "relation": data.get("relation", "RELATED_TO"),
                    "target": v,
                    "evidence": data.get("evidence", ""),
                })
        return matched

    def to_cypher_subgraph(self, entities: List[str]) -> str:
        """Returns Cypher-like representation of subgraph for given entities."""
        lines = []
        for ent in entities:
            edges = self.traverse(ent, hops=1)
            for e in edges:
                lines.append(f"(:Entity {{name: '{e['source']}'}})-[:{e['relation']}]->(:Entity {{name: '{e['target']}'}})")
        return "\n".join(lines) if lines else "// No graph triples discovered"

    def clear(self) -> None:
        self.graph.clear()
        self._save_to_disk()


# Singleton Knowledge Graph Store
_kg_instance: Optional[KnowledgeGraphStore] = None


def get_graph_store() -> KnowledgeGraphStore:
    global _kg_instance
    if _kg_instance is None:
        _kg_instance = KnowledgeGraphStore()
    return _kg_instance
