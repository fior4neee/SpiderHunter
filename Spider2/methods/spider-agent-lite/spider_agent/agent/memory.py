import os
import json
import uuid
import time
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
    """
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        self.model_name = model_name
        self.model = None
        if _SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.model = SentenceTransformer(model_name)
                logger.info(f"Loaded embedding model: {model_name}")
            except Exception as e:
                logger.warning(f"Could not load SentenceTransformer '{model_name}': {e}. Using fallback embedder.")
                self.model = None

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 768))
        if self.model is not None:
            try:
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

    def _jaccard_similarity(self, text_a: str, text_b: str) -> float:
        """
        Token-level Jaccard similarity of alphanumeric token sets.
        Provides a sparse-model-safe duplicate signal when cosine scores are noisy.
        """
        tokens_a = set(w.lower() for w in text_a.split() if w.isalnum())
        tokens_b = set(w.lower() for w in text_b.split() if w.isalnum())
        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0
        intersection = len(tokens_a & tokens_b)
        union = len(tokens_a | tokens_b)
        return intersection / union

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

    def load_memories_from_file(self, file_path: str) -> int:
        """
        Pre-loads existing procedural memory items from a saved json snapshot (e.g. agemem_store_latest.json).
        """
        if not os.path.exists(file_path):
            logger.warning(f"Memory file not found: {file_path}")
            return 0
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                items = json.load(f)
            count = 0
            for item in items:
                content = item.get("content", "")
                metadata = item.get("metadata", {})
                saved_id = item.get("memory_id", None)
                if content:
                    res = self.add_memory(content, metadata, memory_id=saved_id)
                    if res.get("status") == "success":
                        count += 1
            logger.info(f"Loaded {count} initial memory entries from {file_path}")
            return count
        except Exception as e:
            logger.error(f"Failed to load initial memory store from {file_path}: {e}")
            return 0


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
