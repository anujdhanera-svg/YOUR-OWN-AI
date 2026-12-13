from __future__ import annotations

import json
import math
import random
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


DIMS = 16
OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3.2:1b"


def distance(a: list[float], b: list[float], metric: str) -> float:
    if len(a) != len(b):
        return float("inf")
    if metric == "manhattan":
        return sum(abs(x - y) for x, y in zip(a, b))
    if metric == "cosine":
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a < 1e-9 or norm_b < 1e-9:
            return 1.0
        return 1.0 - dot / (norm_a * norm_b)
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class BruteForce:
    def __init__(self):
        self.items: dict[int, dict] = {}

    def insert(self, item: dict):
        self.items[item["id"]] = item

    def remove(self, item_id: int):
        self.items.pop(item_id, None)

    def knn(self, query: list[float], k: int, metric: str) -> list[tuple[float, int]]:
        results = [
            (distance(query, item["embedding"], metric), item["id"])
            for item in self.items.values()
        ]
        results.sort(key=lambda value: (value[0], value[1]))
        return results[:k]


class KDNode:
    def __init__(self, item: dict):
        self.item = item
        self.left: KDNode | None = None
        self.right: KDNode | None = None


class KDTree:
    def __init__(self, dims: int):
        self.dims = dims
        self.root: KDNode | None = None

    def rebuild(self, items: list[dict]):
        self.root = None
        for item in items:
            self.root = self._insert(self.root, item, 0)

    def _insert(self, node: KDNode | None, item: dict, depth: int) -> KDNode:
        if node is None:
            return KDNode(item)
        axis = depth % self.dims
        if item["embedding"][axis] < node.item["embedding"][axis]:
            node.left = self._insert(node.left, item, depth + 1)
        else:
            node.right = self._insert(node.right, item, depth + 1)
        return node

    def knn(self, query: list[float], k: int, metric: str) -> list[tuple[float, int]]:
        best: list[tuple[float, int]] = []

        def visit(node: KDNode | None, depth: int):
            if node is None:
                return
            candidate = (
                distance(query, node.item["embedding"], metric),
                node.item["id"],
            )
            if len(best) < k:
                best.append(candidate)
                best.sort(key=lambda value: (-value[0], -value[1]))
            elif candidate[0] < best[0][0]:
                best[0] = candidate
                best.sort(key=lambda value: (-value[0], -value[1]))

            axis = depth % self.dims
            diff = query[axis] - node.item["embedding"][axis]
            closer = node.left if diff < 0 else node.right
            farther = node.right if diff < 0 else node.left
            visit(closer, depth + 1)

            threshold = abs(diff)
            if metric == "euclidean":
                threshold = abs(diff)
            elif metric == "manhattan":
                threshold = abs(diff)
            else:
                threshold = 0
            if len(best) < k or threshold < best[0][0]:
                visit(farther, depth + 1)

        visit(self.root, 0)
        best.sort(key=lambda value: (value[0], value[1]))
        return best


class HNSW:
    def __init__(self, m: int = 16, ef_build: int = 200):
        self.m = m
        self.ef_build = ef_build
        self.nodes: dict[int, dict] = {}
        self.level_rng = random.Random(42)
        self.top_level = -1
        self.entry_point: int | None = None

    def _random_level(self) -> int:
        level = 0
        while level < 16 and self.level_rng.random() < 0.25:
            level += 1
        return level

    def insert(self, item: dict, metric: str = "cosine"):
        item_id = item["id"]
        level = self._random_level()
        node = {
            "item": item,
            "level": level,
            "neighbors": {lyr: set() for lyr in range(level + 1)},
        }

        if self.entry_point is None:
            self.nodes[item_id] = node
            self.entry_point = item_id
            self.top_level = level
            return

        current = self.entry_point
        for lyr in range(self.top_level, level, -1):
            current = self._greedy_search(
                item["embedding"], current, lyr, metric
            )

        for lyr in range(min(level, self.top_level), -1, -1):
            candidates = self._beam_search(
                item["embedding"],
                current,
                lyr,
                self.ef_build,
                metric,
            )
            selected = sorted(candidates, key=lambda pair: pair[0])[
                : min(self.m, len(candidates))
            ]
            node["neighbors"][lyr] = {candidate_id for _, candidate_id in selected}
            for _, candidate_id in selected:
                candidate_node = self.nodes[candidate_id]
                if lyr not in candidate_node["neighbors"]:
                    candidate_node["neighbors"][lyr] = set()
                candidate_node["neighbors"][lyr].add(item_id)
                if len(candidate_node["neighbors"][lyr]) > self.m:
                    overflow = sorted(
                        candidate_node["neighbors"][lyr],
                        key=lambda neighbor_id: distance(
                            candidate_node["item"]["embedding"],
                            node["item"]["embedding"]
                            if neighbor_id == item_id
                            else self.nodes[neighbor_id]["item"]["embedding"],
                            metric,
                        ),
                    )[self.m:]
                    candidate_node["neighbors"][lyr].difference_update(overflow)
            if candidates:
                current = min(candidates, key=lambda pair: pair[0])[1]

        self.nodes[item_id] = node
        if level > self.top_level:
            self.top_level = level
            self.entry_point = item_id

    def _greedy_search(
        self,
        query: list[float],
        start_id: int,
        level: int,
        metric: str,
    ) -> int:
        current = start_id
        while True:
            current_distance = distance(
                query,
                self.nodes[current]["item"]["embedding"],
                metric,
            )
            better = current
            better_distance = current_distance
            for neighbor_id in self.nodes[current]["neighbors"].get(level, set()):
                neighbor = self.nodes[neighbor_id]
                neighbor_distance = distance(
                    query, neighbor["item"]["embedding"], metric
                )
                if neighbor_distance < better_distance:
                    better = neighbor_id
                    better_distance = neighbor_distance
            if better == current:
                return current
            current = better

    def _beam_search(
        self,
        query: list[float],
        start_id: int,
        level: int,
        ef: int,
        metric: str,
    ) -> list[tuple[float, int]]:
        visited = {start_id}
        candidates = [
            (
                distance(
                    query,
                    self.nodes[start_id]["item"]["embedding"],
                    metric,
                ),
                start_id,
            )
        ]
        frontier = list(candidates)
        while frontier:
            _, current_id = min(frontier, key=lambda pair: pair[0])
            frontier.remove(min(frontier, key=lambda pair: pair[0]))
            for neighbor_id in self.nodes[current_id]["neighbors"].get(level, set()):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    neighbor_distance = distance(
                        query,
                        self.nodes[neighbor_id]["item"]["embedding"],
                        metric,
                    )
                    candidate = (neighbor_distance, neighbor_id)
                    candidates.append(candidate)
                    frontier.append(candidate)
                    if len(candidates) > ef:
                        candidates.sort(key=lambda pair: pair[0])
                        candidates = candidates[:ef]
                        if frontier:
                            frontier = [
                                pair for pair in frontier
                                if pair in candidates
                            ]
        candidates.sort(key=lambda pair: pair[0])
        return candidates[:ef]

    def knn(
        self, query: list[float], k: int, ef: int = 50, metric: str = "cosine"
    ) -> list[tuple[float, int]]:
        if self.entry_point is None:
            return []
        current = self.entry_point
        for lyr in range(self.top_level, 0, -1):
            current = self._greedy_search(query, current, lyr, metric)
        candidates = self._beam_search(query, current, 0, max(ef, k), metric)
        candidates.sort(key=lambda pair: (pair[0], pair[1]))
        return candidates[:k]

    def remove(self, item_id: int):
        node = self.nodes.pop(item_id, None)
        if node is None:
            return
        for neighbors in node["neighbors"].values():
            for neighbor_id in neighbors:
                if neighbor_id in self.nodes:
                    for neighbor_neighbors in self.nodes[neighbor_id]["neighbors"].values():
                        neighbor_neighbors.discard(item_id)
        if self.entry_point == item_id:
            self.entry_point = next(iter(self.nodes), None)
            self.top_level = max(
                (self.nodes[item_id]["level"] for item_id in self.nodes),
                default=-1,
            )

    def info(self) -> dict:
        nodes_per_level = [0] * (self.top_level + 1)
        edges_per_level = [0] * (self.top_level + 1)
        nodes = []
        edges = []
        for item_id, node in self.nodes.items():
            nodes.append({
                "id": item_id,
                "metadata": node["item"]["metadata"],
                "category": node["item"]["category"],
                "maxLyr": node["level"],
            })
            for lyr in range(node["level"] + 1):
                nodes_per_level[lyr] += 1
                for neighbor_id in node["neighbors"].get(lyr, set()):
                    edges_per_level[lyr] += 1
                    if item_id < neighbor_id:
                        edges.append({
                            "src": item_id,
                            "dst": neighbor_id,
                            "lyr": lyr,
                        })
        return {
            "topLayer": self.top_level,
            "nodeCount": len(self.nodes),
            "nodesPerLayer": nodes_per_level,
            "edgesPerLayer": edges_per_level,
            "nodes": nodes,
            "edges": edges,
        }


class VectorDB:
    def __init__(self, dims: int):
        self.dims = dims
        self.store: dict[int, dict] = {}
        self.next_id = 1
        self.brute = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self.lock = threading.RLock()

    def insert(self, metadata: str, category: str, embedding: list[float]) -> int:
        with self.lock:
            item = {
                "id": self.next_id,
                "metadata": metadata,
                "category": category,
                "embedding": embedding,
            }
            self.next_id += 1
            self.store[item["id"]] = item
            self.brute.insert(item)
            self.kdt.rebuild(list(self.store.values()))
            self.hnsw.insert(item, "cosine")
            return item["id"]

    def remove(self, item_id: int) -> bool:
        with self.lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.brute.remove(item_id)
            self.hnsw.remove(item_id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def all(self) -> list[dict]:
        with self.lock:
            return list(self.store.values())

    def search(
        self,
        query: list[float],
        k: int,
        metric: str,
        algorithm: str,
    ) -> dict:
        with self.lock:
            start = time.perf_counter_ns()
            if algorithm == "bruteforce":
                raw = self.brute.knn(query, k, metric)
            elif algorithm == "kdtree":
                raw = self.kdt.knn(query, k, metric)
            else:
                raw = self.hnsw.knn(query, k, 50, metric)
            latency_us = (time.perf_counter_ns() - start) // 1000

            results = []
            for dist, item_id in raw:
                item = self.store.get(item_id)
                if item:
                    results.append({
                        "id": item_id,
                        "metadata": item["metadata"],
                        "category": item["category"],
                        "distance": dist,
                        "embedding": item["embedding"],
                    })
            return {
                "results": results,
                "latencyUs": latency_us,
                "algo": algorithm,
                "metric": metric,
            }

    def benchmark(self, query: list[float], k: int, metric: str) -> dict:
        with self.lock:
            timings = {}
            for name, function in (
                ("bruteforce", lambda: self.brute.knn(query, k, metric)),
                ("kdtree", lambda: self.kdt.knn(query, k, metric)),
                ("hnsw", lambda: self.hnsw.knn(query, k, 50, metric)),
            ):
                start = time.perf_counter_ns()
                function()
                timings[name + "Us"] = (time.perf_counter_ns() - start) // 1000
            return {
                "bruteforceUs": timings["bruteforceUs"],
                "kdtreeUs": timings["kdtreeUs"],
                "hnswUs": timings["hnswUs"],
                "itemCount": len(self.store),
            }


class DocumentDB:
    def __init__(self):
        self.store: dict[int, dict] = {}
        self.brute = BruteForce()
        self.hnsw = HNSW(16, 200)
        self.next_id = 1
        self.dims = 0
        self.lock = threading.RLock()

    def insert(self, title: str, text: str, embedding: list[float]) -> int:
        with self.lock:
            if self.dims == 0:
                self.dims = len(embedding)
            item = {
                "id": self.next_id,
                "title": title,
                "text": text,
                "embedding": embedding,
            }
            self.next_id += 1
            self.store[item["id"]] = item
            vector_item = {
                "id": item["id"],
                "metadata": title,
                "category": "doc",
                "embedding": embedding,
            }
            self.brute.insert(vector_item)
            self.hnsw.insert(vector_item, "cosine")
            return item["id"]

    def remove(self, item_id: int) -> bool:
        with self.lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.brute.remove(item_id)
            self.hnsw.remove(item_id)
            return True

    def all(self) -> list[dict]:
        with self.lock:
            return list(self.store.values())

    def search(
        self, query: list[float], k: int, max_distance: float = 0.7
    ) -> list[tuple[float, dict]]:
        with self.lock:
            raw = (
                self.brute.knn(query, k, "cosine")
                if len(self.store) < 10
                else self.hnsw.knn(query, k, 50, "cosine")
            )
            return [
                (dist, self.store[item_id])
                for dist, item_id in raw
                if item_id in self.store and dist <= max_distance
            ]


class OllamaClient:
    def __init__(self):
        self.embed_model = EMBED_MODEL
        self.gen_model = GEN_MODEL

    def _post(self, path: str, payload: dict, timeout: float) -> dict | None:
        request = urllib.request.Request(
            OLLAMA_URL + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None

    def is_available(self) -> bool:
        try:
            with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2):
                return True
        except (urllib.error.URLError, TimeoutError):
            return False

    def embed(self, text: str) -> list[float]:
        data = self._post(
            "/api/embeddings",
            {"model": self.embed_model, "prompt": text},
            30,
        )
        if not data or not isinstance(data.get("embedding"), list):
            return []
        return [float(value) for value in data["embedding"]]

    def generate(self, prompt: str) -> str:
        data = self._post(
            "/api/generate",
            {"model": self.gen_model, "prompt": prompt, "stream": False},
            180,
        )
        if not data:
            return "ERROR: Ollama unavailable. Run: ollama serve"
        return str(data.get("response", ""))


def chunk_text(text: str, chunk_words: int = 250, overlap: int = 30) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]
    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
    return chunks


DEMO_VECTORS = [
    ("Linked List: nodes connected by pointers", "cs", [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]),
    ("Binary Search Tree: O(log n) search and insert", "cs", [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]),
    ("Dynamic Programming: memoization overlapping subproblems", "cs", [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]),
    ("Graph BFS and DFS: breadth and depth first traversal", "cs", [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]),
    ("Hash Table: O(1) lookup with collision chaining", "cs", [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]),
    ("Calculus: derivatives integrals and limits", "math", [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]),
    ("Linear Algebra: matrices eigenvalues eigenvectors", "math", [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]),
    ("Probability: distributions random variables Bayes theorem", "math", [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]),
    ("Number Theory: primes modular arithmetic RSA cryptography", "math", [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]),
    ("Combinatorics: permutations combinations generating functions", "math", [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]),
    ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]),
    ("Sushi: vinegared rice raw fish and nori rolls", "food", [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]),
    ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food", [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]),
    ("Tacos: corn tortillas with carnitas salsa and cilantro", "food", [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]),
    ("Croissant: laminated pastry with buttery flaky layers", "food", [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]),
    ("Basketball: fast-paced shooting dribbling slam dunks", "sports", [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]),
    ("Football: tackles touchdowns field goals and strategy", "sports", [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]),
    ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports", [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]),
    ("Chess: openings endgames tactics strategic board game", "sports", [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]),
    ("Swimming: butterfly freestyle backstroke Olympic competition", "sports", [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]),
]


db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()
for metadata, category, embedding in DEMO_VECTORS:
    db.insert(metadata, category, embedding)


class VectorDBHandler(BaseHTTPRequestHandler):
    server_version = "PythonVectorDB/1.0"

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, status: int, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/":
            html = (Path(__file__).with_name("index.html")).read_text(
                encoding="utf-8"
            )
            body = html.encode("utf-8")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/search":
            try:
                query_vector = [
                    float(value)
                    for value in query.get("v", [""])[0].split(",")
                    if value
                ]
            except ValueError:
                query_vector = []
            if len(query_vector) != DIMS:
                self._json(400, {"error": f"need {DIMS}D vector"})
                return
            k = int(query.get("k", ["5"])[0])
            metric = query.get("metric", ["cosine"])[0]
            algorithm = query.get("algo", ["hnsw"])[0]
            self._json(
                200,
                db.search(query_vector, k, metric, algorithm),
            )
            return

        if path == "/items":
            self._json(200, db.all())
            return

        if path == "/benchmark":
            try:
                query_vector = [
                    float(value)
                    for value in query.get("v", [""])[0].split(",")
                    if value
                ]
            except ValueError:
                query_vector = []
            if len(query_vector) != DIMS:
                self._json(400, {"error": f"need {DIMS}D vector"})
                return
            k = int(query.get("k", ["5"])[0])
            metric = query.get("metric", ["cosine"])[0]
            self._json(200, db.benchmark(query_vector, k, metric))
            return

        if path == "/hnsw-info":
            self._json(200, db.hnsw.info())
            return

        if path == "/doc/list":
            docs = []
            for item in doc_db.all():
                preview = item["text"][:120]
                if len(item["text"]) > 120:
                    preview += "..."
                docs.append({
                    "id": item["id"],
                    "title": item["title"],
                    "preview": preview,
                    "words": len(item["text"].split()),
                })
            self._json(200, docs)
            return

        if path == "/status":
            self._json(200, {
                "ollamaAvailable": ollama.is_available(),
                "embedModel": ollama.embed_model,
                "genModel": ollama.gen_model,
                "docCount": len(doc_db.store),
                "docDims": doc_db.dims,
                "demoDims": DIMS,
                "demoCount": len(db.store),
            })
            return

        if path == "/stats":
            self._json(200, {
                "count": len(db.store),
                "dims": DIMS,
                "algorithms": ["bruteforce", "kdtree", "hnsw"],
                "metrics": ["euclidean", "cosine", "manhattan"],
            })
            return

        self._json(404, {"error": "not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._body()

        if path == "/insert":
            metadata = str(body.get("metadata", "")).strip()
            category = str(body.get("category", "")).strip()
            embedding = body.get("embedding")
            if not metadata or not isinstance(embedding, list):
                self._json(400, {"error": "invalid body"})
                return
            try:
                embedding = [float(value) for value in embedding]
            except (TypeError, ValueError):
                self._json(400, {"error": "invalid body"})
                return
            if len(embedding) != DIMS:
                self._json(400, {"error": "invalid body"})
                return
            item_id = db.insert(metadata, category or "custom", embedding)
            self._json(200, {"id": item_id})
            return

        if path == "/doc/insert":
            title = str(body.get("title", "")).strip()
            text = str(body.get("text", "")).strip()
            if not title or not text:
                self._json(400, {"error": "need title and text"})
                return
            chunks = chunk_text(text)
            ids = []
            for index, chunk in enumerate(chunks):
                embedding = ollama.embed(chunk)
                if not embedding:
                    self._json(400, {
                        "error": "Ollama unavailable. Install Ollama, then run: "
                                 "ollama pull nomic-embed-text && ollama pull llama3.2"
                    })
                    return
                chunk_title = (
                    f"{title} [{index + 1}/{len(chunks)}]"
                    if len(chunks) > 1
                    else title
                )
                ids.append(doc_db.insert(chunk_title, chunk, embedding))
            self._json(200, {
                "ids": ids,
                "chunks": len(chunks),
                "dims": doc_db.dims,
            })
            return

        if path == "/doc/search":
            question = str(body.get("question", "")).strip()
            k = int(body.get("k", 3))
            if not question:
                self._json(400, {"error": "need question"})
                return
            query_embedding = ollama.embed(question)
            if not query_embedding:
                self._json(400, {"error": "Ollama unavailable"})
                return
            contexts = []
            for dist, item in doc_db.search(query_embedding, k):
                contexts.append({
                    "id": item["id"],
                    "title": item["title"],
                    "distance": dist,
                })
            self._json(200, {"contexts": contexts})
            return

        if path == "/doc/ask":
            question = str(body.get("question", "")).strip()
            k = int(body.get("k", 3))
            if not question:
                self._json(400, {"error": "need question"})
                return
            query_embedding = ollama.embed(question)
            if not query_embedding:
                self._json(400, {"error": "Ollama unavailable"})
                return
            hits = doc_db.search(query_embedding, k)
            context = "".join(
                f"[{index}] {item['title']}:\n{item['text']}\n\n"
                for index, (_, item) in enumerate(hits, 1)
            )
            prompt = (
                "You are a helpful assistant. Answer the user's question directly. "
                "Use the provided context if it contains relevant information. "
                "If it doesn't, just use your own general knowledge. "
                "Do not mention the context or provided text. Answer naturally.\n\n"
                f"Context:\n{context}"
                f"Question: {question}\n\nAnswer:"
            )
            answer = ollama.generate(prompt)
            contexts = [
                {
                    "id": item["id"],
                    "title": item["title"],
                    "text": item["text"],
                    "distance": dist,
                }
                for dist, item in hits
            ]
            self._json(200, {
                "answer": answer,
                "model": ollama.gen_model,
                "contexts": contexts,
                "docCount": len(doc_db.store),
            })
            return

        self._json(404, {"error": "not found"})

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/delete/"):
            try:
                item_id = int(path.rsplit("/", 1)[1])
            except ValueError:
                self._json(400, {"ok": False})
                return
            self._json(200, {"ok": db.remove(item_id)})
            return

        if path.startswith("/doc/delete/"):
            try:
                item_id = int(path.rsplit("/", 1)[1])
            except ValueError:
                self._json(400, {"ok": False})
                return
            self._json(200, {"ok": doc_db.remove(item_id)})
            return

        self._json(404, {"error": "not found"})

    def log_message(self, format, *args):
        print("%s - - [%s] %s" % (
            self.address_string(),
            self.log_date_time_string(),
            format % args,
        ))


def main():
    host = "0.0.0.0"
    port = 8080
    ollama_up = ollama.is_available()
    print("=== VectorDB Engine (Python) ===")
    print("http://localhost:8080")
    print(f"{len(db.store)} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print("Ollama:", "ONLINE" if ollama_up else "OFFLINE")
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")
    server = ThreadingHTTPServer((host, port), VectorDBHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
