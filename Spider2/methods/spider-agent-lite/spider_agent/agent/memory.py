import os
import copy
import json
import uuid
import time
import hashlib
import threading
from collections import OrderedDict
# pyrefly: ignore [missing-import]
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger("spider_agent.memory")

try:
    from sentence_transformers import SentenceTransformer
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False


class Embedder:
    """
    Dynamic embedding utility using sentence-transformers (e.g., all-mpnet-base-v2)
    with a robust fallback to deterministic TF-IDF / term-frequency vectorization.

    The SentenceTransformer is loaded once per process and shared by every Embedder
    (parallel rollouts run as threads), with a lock around encode because the
    tokenizer is not safe to use from several threads at once.
    """
    _shared_models: Dict[str, Any] = {}
    _shared_locks: Dict[str, threading.Lock] = {}
    _load_lock = threading.Lock()

    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        self.model_name = model_name
        self.model = None
        self._encode_lock = None
        if _SENTENCE_TRANSFORMERS_AVAILABLE:
            with Embedder._load_lock:
                if model_name not in Embedder._shared_models:
                    try:
                        Embedder._shared_models[model_name] = SentenceTransformer(model_name)
                        logger.info(f"Loaded embedding model: {model_name}")
                    except Exception as e:
                        logger.warning(f"Could not load SentenceTransformer '{model_name}': {e}. Using fallback embedder.")
                        Embedder._shared_models[model_name] = None
                    Embedder._shared_locks[model_name] = threading.Lock()
                self.model = Embedder._shared_models[model_name]
                self._encode_lock = Embedder._shared_locks[model_name]

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 768))
        if self.model is not None:
            try:
                with self._encode_lock:
                    embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
                # Normalize for cosine similarity
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                return embeddings / norms
            except Exception as e:
                logger.warning(f"Error encoding with SentenceTransformer: {e}. Using fallback embedder.")
        
        # Fallback term-frequency vector encoding (dim 256)
        embeddings = []
        for text in texts:
            vec = np.zeros(256, dtype=np.float32)
            words = text.lower().split()
            for w in words:
                h = sum(ord(c) for c in w) % 256
                vec[h] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)

    # ---- Per-text embedding cache ------------------------------------------------
    # A memory's embedding depends only on its own text and the model, so it is
    # computed once and reused (embedding one text alone or in a batch gives the
    # same vector to ~1e-7). Shared by every Embedder in the process and saved to
    # disk so a restarted run does not re-embed the whole memory bank.
    _text_cache: Dict[str, Dict[str, np.ndarray]] = {}
    _text_cache_lock = threading.Lock()

    @staticmethod
    def _text_key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _model_dim(self) -> Optional[int]:
        try:
            return int(self.model.get_sentence_embedding_dimension())
        except Exception:
            return None

    def encode_cached(self, texts: List[str]) -> np.ndarray:
        """encode(), but each distinct text is embedded at most once per model."""
        if not texts or self.model is None:
            return self.encode(texts)
        keys = [self._text_key(t) for t in texts]
        with Embedder._text_cache_lock:
            cache = Embedder._text_cache.setdefault(self.model_name, {})
            missing = {}
            for k, t in zip(keys, texts):
                if k not in cache and k not in missing:
                    missing[k] = t
        if missing:
            vecs = self.encode(list(missing.values()))
            dim = self._model_dim()
            if dim is not None and vecs.ndim == 2 and vecs.shape[1] != dim:
                # encode() fell back to the term-frequency vectors: don't cache those
                return self.encode(texts)
            with Embedder._text_cache_lock:
                for k, v in zip(missing.keys(), vecs):
                    cache[k] = v
        with Embedder._text_cache_lock:
            return np.stack([cache[k] for k in keys])

    @classmethod
    def load_text_cache(cls, path: str, model_name: str = "all-mpnet-base-v2") -> int:
        if not path or not os.path.exists(path):
            return 0
        try:
            data = np.load(path, allow_pickle=False)
            keys, vecs = data["keys"], data["vecs"]
            with cls._text_cache_lock:
                cache = cls._text_cache.setdefault(model_name, {})
                for k, v in zip(keys, vecs):
                    cache.setdefault(str(k), v)
            logger.info(f"Loaded {len(keys)} cached memory embeddings from {path}")
            return len(keys)
        except Exception as e:
            logger.warning(f"Could not read embedding cache {path}: {e}")
            return 0

    @classmethod
    def save_text_cache(cls, path: str, model_name: str = "all-mpnet-base-v2") -> int:
        with cls._text_cache_lock:
            cache = dict(cls._text_cache.get(model_name, {}))
        if not path or not cache:
            return 0
        tmp = path + ".tmp.npz"
        np.savez(tmp, keys=np.array(list(cache.keys())), vecs=np.stack(list(cache.values())))
        os.replace(tmp, path)
        return len(cache)


@dataclass
class MemoryItem:
    memory_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    embedding: Optional[np.ndarray] = None


class MemoryStore:
    """
    Long-Term Memory (LTM) dynamic vector store M_t.
    """
    def __init__(self, embedder: Optional[Embedder] = None, duplicate_threshold: float = 0.85):
        self.embedder = embedder or Embedder()
        self.memories: Dict[str, MemoryItem] = {}
        self.duplicate_threshold = duplicate_threshold

    @staticmethod
    def _tokens(text: str) -> set:
        return set(w.lower() for w in text.split() if w.isalnum())

    @staticmethod
    def _jaccard_sets(tokens_a: set, tokens_b: set) -> float:
        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0
        return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)

    def _jaccard_similarity(self, text_a: str, text_b: str) -> float:
        """
        Token-level Jaccard similarity of alphanumeric token sets.
        Provides a sparse-model-safe duplicate signal when cosine scores are noisy.
        """
        return self._jaccard_sets(self._tokens(text_a), self._tokens(text_b))

    def duplicate_check(self, content: str) -> Optional[Dict[str, Any]]:
        """
        Checks whether a semantically near-duplicate already exists in M_t.

        Strategy:
        - Cosine similarity (via Embedder, normalized) >= self.duplicate_threshold, OR
        - Token-level Jaccard similarity >= 0.70
        fires the duplicate gate.

        Returns:
            None if the content is unique and safe to insert.
            A dict with {"duplicate_id", "existing_content", "cosine_score", "jaccard_score"}
            if a near-duplicate is found.
        """
        if not self.memories:
            return None

        query_emb = self.embedder.encode([content])[0]
        items = list(self.memories.values())
        embeddings = np.array([item.embedding for item in items])
        cosine_scores = np.dot(embeddings, query_emb)

        for idx, item in enumerate(items):
            cos_score = float(cosine_scores[idx])
            jac_score = self._jaccard_similarity(content, item.content)
            if cos_score >= self.duplicate_threshold or jac_score >= 0.70:
                logger.info(
                    f"Duplicate detected for new content (cos={cos_score:.3f}, jac={jac_score:.3f}) "
                    f"-> existing [{item.memory_id}]: {item.content[:60]}..."
                )
                return {
                    "duplicate_id": item.memory_id,
                    "existing_content": item.content,
                    "cosine_score": round(cos_score, 4),
                    "jaccard_score": round(jac_score, 4)
                }
        return None

    def add_memory(self, content: str, metadata: Optional[Dict[str, Any]] = None, memory_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Inserts a new high-signal string and metadata tags into M_t.
        Performs duplicate_check() before insertion.
        If memory_id is provided (e.g. from a saved snapshot), reuses it instead of generating a new one.
        """
        if memory_id and memory_id in self.memories:
            return {
                "status": "duplicate",
                "memory_id": memory_id,
                "message": f"Memory '{memory_id}' already exists in M_t."
            }

        dup = self.duplicate_check(content)
        if dup is not None:
            logger.info(f"Add_memory rejected (duplicate): cos={dup['cosine_score']}, jac={dup['jaccard_score']}")
            return {
                "status": "duplicate",
                "memory_id": dup["duplicate_id"],
                "message": (
                    f"Near-duplicate already exists in M_t as '{dup['duplicate_id']}' "
                    f"(cosine={dup['cosine_score']}, jaccard={dup['jaccard_score']}). "
                    f"Existing content: {dup['existing_content'][:120]}"
                )
            }

        if not memory_id:
            memory_id = f"mem_{uuid.uuid4().hex[:8]}"
        metadata = metadata or {}
        embedding = self.embedder.encode([content])[0]

        item = MemoryItem(
            memory_id=memory_id,
            content=content,
            metadata=metadata,
            timestamp=time.time(),
            embedding=embedding
        )
        self.memories[memory_id] = item
        logger.info(f"Added memory [{memory_id}]: {content[:50]}...")
        return {
            "status": "success",
            "memory_id": memory_id,
            "message": f"Successfully stored memory '{memory_id}'."
        }

    def update_memory(self, memory_id: str, content: str) -> Dict[str, Any]:
        """
        Modifies an existing memory entry in M_t when rules or schemas change.
        """
        if memory_id not in self.memories:
            return {
                "status": "error",
                "memory_id": memory_id,
                "message": f"Memory ID '{memory_id}' not found."
            }
        
        item = self.memories[memory_id]
        item.content = content
        item.timestamp = time.time()
        item.embedding = self.embedder.encode([content])[0]
        logger.info(f"Updated memory [{memory_id}]: {content[:50]}...")
        return {
            "status": "success",
            "memory_id": memory_id,
            "message": f"Successfully updated memory '{memory_id}'."
        }

    def delete_memory(self, memory_id: str, confirmation: bool = True) -> Dict[str, Any]:
        """
        Permanently expels stale or incorrect entries from M_t.
        """
        if not confirmation:
            return {
                "status": "cancelled",
                "memory_id": memory_id,
                "message": "Deletion cancelled because confirmation was False."
            }
        if memory_id not in self.memories:
            return {
                "status": "error",
                "memory_id": memory_id,
                "message": f"Memory ID '{memory_id}' not found."
            }
        del self.memories[memory_id]
        logger.info(f"Deleted memory [{memory_id}]")
        return {
            "status": "success",
            "memory_id": memory_id,
            "message": f"Successfully deleted memory '{memory_id}'."
        }

    def retrieve_memory(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Performs semantic vector similarity search over M_t and returns top-k matched entries.
        """
        if not self.memories:
            return []
        
        query_emb = self.embedder.encode([query])[0]
        items = list(self.memories.values())
        embeddings = np.array([item.embedding for item in items])
        
        # Cosine similarity (embeddings are normalized)
        similarities = np.dot(embeddings, query_emb)
        
        # Sort descending
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            item = items[idx]
            sim = float(similarities[idx])
            results.append({
                "memory_id": item.memory_id,
                "content": item.content,
                "metadata": item.metadata,
                "similarity_score": round(sim, 4)
            })
        return results

    def get_all_memories(self) -> List[Dict[str, Any]]:
        return [
            {
                "memory_id": item.memory_id,
                "content": item.content,
                "metadata": item.metadata,
                "timestamp": item.timestamp
            }
            for item in self.memories.values()
        ]

    def clear(self):
        self.memories.clear()

    def reset(self):
        """
        Explicit clean-slate reset of M_t for new rollout initialization.
        Guarantees M_t <- empty-set at the start of each parallel rollout trajectory.
        """
        self.memories.clear()
        logger.info("MemoryStore reset: M_t <- empty-set for new rollout.")

    # Per-process cache of parsed + embedded snapshot files, keyed by
    # (path, mtime, size, model). The parallel rollouts of a task all load the same
    # files, so only the first one pays for parsing and embedding.
    _file_cache: Dict[Tuple, List[Tuple[str, str, Dict[str, Any], np.ndarray]]] = {}
    _file_cache_lock = threading.Lock()
    _FILE_CACHE_MAX = 4

    def _embedded_file_items(self, file_path: str):
        st = os.stat(file_path)
        key = (os.path.abspath(file_path), st.st_mtime_ns, st.st_size,
               getattr(self.embedder, "model_name", "?"))
        with MemoryStore._file_cache_lock:
            cached = MemoryStore._file_cache.get(key)
            if cached is not None:
                return cached
            with open(file_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            rows = [(it.get("memory_id"), it.get("content", ""), it.get("metadata", {}) or {})
                    for it in raw if it.get("content", "")]
            texts = [c for _, c, _ in rows]
            enc = getattr(self.embedder, "encode_cached", self.embedder.encode)
            embs = enc(texts) if rows else np.empty((0, 0))
            entry = [(mid, c, md, embs[i]) for i, (mid, c, md) in enumerate(rows)]
            if len(MemoryStore._file_cache) >= MemoryStore._FILE_CACHE_MAX:
                MemoryStore._file_cache.pop(next(iter(MemoryStore._file_cache)))
            MemoryStore._file_cache[key] = entry
            return entry

    def load_memories_from_file(self, file_path: str) -> int:
        """
        Pre-loads existing procedural memory items from a saved json snapshot (e.g. agemem_store_latest.json).

        Same result as calling add_memory() on each item in order (same ids, same
        duplicate gate: cosine >= duplicate_threshold or Jaccard >= 0.70 against what
        is already in the store), but embeddings are computed in one batch, cached
        across rollouts, and the duplicate gate is vectorised.
        """
        if not os.path.exists(file_path):
            logger.warning(f"Memory file not found: {file_path}")
            return 0
        try:
            entries = self._embedded_file_items(file_path)
            items = list(self.memories.values())
            emb_rows = [it.embedding for it in items]
            tok_rows = [self._tokens(it.content) for it in items]
            emb_mat = np.array(emb_rows) if emb_rows else None
            pending = []  # accepted in this call, not yet stacked into emb_mat
            count = 0
            for saved_id, content, metadata, emb in entries:
                if saved_id and saved_id in self.memories:
                    continue
                cos_hit = False
                if emb_mat is not None and float(np.max(emb_mat @ emb)) >= self.duplicate_threshold:
                    cos_hit = True
                if not cos_hit and pending:
                    cos_hit = float(np.max(np.array(pending) @ emb)) >= self.duplicate_threshold
                if cos_hit:
                    continue
                toks = self._tokens(content)
                if any(self._jaccard_sets(toks, t) >= 0.70 for t in tok_rows):
                    continue
                memory_id = saved_id or f"mem_{uuid.uuid4().hex[:8]}"
                self.memories[memory_id] = MemoryItem(
                    memory_id=memory_id, content=content, metadata=dict(metadata),
                    timestamp=time.time(), embedding=emb,
                )
                tok_rows.append(toks)
                pending.append(emb)
                count += 1
            logger.info(f"Loaded {count} initial memory entries from {file_path}")
            return count
        except Exception as e:
            logger.error(f"Failed to load initial memory store from {file_path}: {e}")
            return 0

    # ---- Shared starting bank -----------------------------------------------------
    # The K rollouts of a task all start from the same files, so the loaded and
    # duplicate-checked bank is built once and each rollout gets its own copy.
    # Results are kept per prefix of the file list: the old run's bank never
    # changes, so later tasks only check this run's new memories against it.
    _bank_cache: "OrderedDict[Tuple, Tuple[List[MemoryItem], List[int]]]" = OrderedDict()
    _bank_lock = threading.Lock()
    _BANK_CACHE_MAX = 4

    def _file_key(self, path: str) -> Tuple:
        st = os.stat(path)
        return (os.path.abspath(path), st.st_mtime_ns, st.st_size,
                getattr(self.embedder, "model_name", "?"), self.duplicate_threshold)

    @staticmethod
    def _copy_items(items: List[MemoryItem]) -> List[MemoryItem]:
        # Embedding arrays are never modified in place (update_memory assigns a new
        # one), so they can be shared; everything else is copied.
        return [MemoryItem(memory_id=it.memory_id, content=it.content,
                           metadata=copy.deepcopy(it.metadata), timestamp=it.timestamp,
                           embedding=it.embedding) for it in items]

    @classmethod
    def _bank_put(cls, key: Tuple, items: List[MemoryItem], counts: List[int]):
        cls._bank_cache[key] = (cls._copy_items(items), list(counts))
        cls._bank_cache.move_to_end(key)
        while len(cls._bank_cache) > cls._BANK_CACHE_MAX:
            cls._bank_cache.popitem(last=False)

    def load_memory_files(self, paths: List[str]) -> List[int]:
        """
        Same result as calling load_memories_from_file(p) for each path in order,
        starting from an empty store; returns the count loaded from each file.
        """
        paths = [p for p in paths if p and os.path.exists(p)]
        if not paths:
            return []
        if self.memories:
            return [self.load_memories_from_file(p) for p in paths]
        try:
            keys = tuple(self._file_key(p) for p in paths)
        except OSError:
            return [self.load_memories_from_file(p) for p in paths]
        with MemoryStore._bank_lock:
            hit = MemoryStore._bank_cache.get(keys)
            if hit is not None:
                MemoryStore._bank_cache.move_to_end(keys)
                items, counts = hit
            else:
                start, counts, n = [], [], 0
                for i in range(len(keys) - 1, 0, -1):
                    pre = MemoryStore._bank_cache.get(keys[:i])
                    if pre is not None:
                        MemoryStore._bank_cache.move_to_end(keys[:i])
                        start, counts, n = pre[0], list(pre[1]), i
                        break
                tmp = MemoryStore(embedder=self.embedder, duplicate_threshold=self.duplicate_threshold)
                tmp.memories = {it.memory_id: it for it in self._copy_items(start)}
                for i in range(n, len(paths)):
                    counts.append(tmp.load_memories_from_file(paths[i]))
                    MemoryStore._bank_put(keys[:i + 1], list(tmp.memories.values()), counts)
                items = list(tmp.memories.values())
        now = time.time()
        for it in self._copy_items(items):
            it.timestamp = now
            self.memories[it.memory_id] = it
        for p, c in zip(paths, counts):
            logger.info(f"Loaded {c} initial memory entries from {p}")
        return list(counts)


class ContextManager:
    """
    Short-Term Memory (STM) manager operating over active prompt context C_t.
    """

    def __init__(self, embedder: Optional['Embedder'] = None, summary_model: str = "gpt-4o-mini"):
        self.embedder = embedder or Embedder()
        self.summary_model = summary_model

    @staticmethod
    def reset(history_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Hard STM clear: collapses C_t to the system message only.
        Called at the Stage 1 -> Stage 2 boundary to prevent direct context leak
        and force the agent to retrieve facts from LTM in Stage 3.

        Returns:
            A new history_messages list containing only the system message.
        """
        if not history_messages:
            return []
        system_msg = history_messages[0]
        logger.info(f"ContextManager.reset(): C_t cleared to system message only ({len(history_messages)-1} turns dropped).")
        return [system_msg]

    def _extract_message_text(self, msg: Dict[str, Any]) -> str:
        content = msg.get("content", "")
        if isinstance(content, list):
            return " ".join([c.get("text", "") for c in content if isinstance(c, dict)])
        return str(content)

    def filter_context(self, history_messages: List[Dict[str, Any]], criteria: str, threshold: float = 0.35) -> Tuple[List[Dict[str, Any]], int]:
        """
        Scans active context C_t and purges messages semantically similar to criteria
        using dense embedding cosine similarity via the shared Embedder.
        Retains system prompt (index 0).
        """
        if not history_messages or len(history_messages) <= 1:
            return history_messages, 0

        criteria_emb = self.embedder.encode([criteria])[0]
        system_msg = history_messages[0]
        dialogue = history_messages[1:]

        filtered_dialogue = []
        removed_count = 0

        for msg in dialogue:
            content_text = self._extract_message_text(msg)
            if content_text.strip():
                msg_emb = self.embedder.encode([content_text])[0]
                similarity = float(np.dot(msg_emb, criteria_emb))
                if similarity >= threshold:
                    logger.info(f"Filter_context removing message (sim={similarity:.3f}): {content_text[:80]}...")
                    removed_count += 1
                    continue
            filtered_dialogue.append(msg)

        new_history = [system_msg] + filtered_dialogue
        return new_history, removed_count

    def summary_context(
        self,
        history_messages: List[Dict[str, Any]],
        span: str = "all",
        summary_text: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Compresses a specified range of dialogue history into a concise summary
        using an LLM call (gpt-4o-mini by default), with truncation fallback.
        `span` can be 'all' or an integer string like '5' (last 5 turns).
        """
        if not history_messages or len(history_messages) <= 1:
            return history_messages

        system_msg = history_messages[0]
        dialogue = history_messages[1:]

        if span.isdigit():
            num_turns = int(span)
            if len(dialogue) <= num_turns:
                to_summarize = dialogue
                remaining = []
            else:
                to_summarize = dialogue[:-num_turns]
                remaining = dialogue[-num_turns:]
        else:
            to_summarize = dialogue
            remaining = []

        if not to_summarize:
            return history_messages

        if summary_text is None:
            conversation_lines = []
            for msg in to_summarize:
                role = msg.get("role", "user")
                content_str = self._extract_message_text(msg)
                conversation_lines.append(f"[{role.upper()}]: {content_str}")
            conversation_text = "\n".join(conversation_lines)

            summary_prompt = (
                "You are a conversation summarization assistant.\n"
                "Your goal is to compress the given conversation span into a concise summary that preserves "
                "all important information, intentions, decisions, and unresolved questions.\n"
                "The summary will later be used to replace the original conversation in the context, so "
                "make sure nothing essential is lost.\n"
                "Instructions:\n"
                "1. Read the provided conversation rounds carefully.\n"
                "2. Identify the main topics, actions, results, and open issues.\n"
                "3. Write a clear, factual summary in natural language.\n"
                "4. Do NOT include greetings, filler text, or redundant phrasing.\n"
                f"Input:\n- Conversation content:\n{conversation_text}\n\n"
                "Output:\n- A concise yet comprehensive summary of the above conversation span."
            )

            try:
                from spider_agent.agent.models import call_llm
                llm_result = call_llm({
                    "model": self.summary_model,
                    "messages": [{"role": "user", "content": [{"type": "text", "text": summary_prompt}]}],
                    "temperature": 0.3,
                    "max_tokens": 1024,
                })
                status, response_text = llm_result[0], llm_result[1]
                if status and response_text:
                    summary_text = response_text.strip()
                    logger.info(f"Summary_context: LLM summary generated ({len(summary_text)} chars)")
            except Exception as e:
                logger.warning(f"LLM summary failed ({e}), using truncation fallback.")

            if summary_text is None:
                condensed_lines = []
                for msg in to_summarize:
                    role = msg.get("role", "user")
                    content_str = self._extract_message_text(msg)
                    condensed_lines.append(f"[{role.upper()}]: {content_str[:120]}...")
                summary_text = "Dialogue Summary:\n" + "\n".join(condensed_lines)

        summary_msg = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"[CONTEXT SUMMARY ({span})]: {summary_text}"
                }
            ]
        }

        return [system_msg, summary_msg] + remaining
