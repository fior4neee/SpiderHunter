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
    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder = embedder or Embedder()
        self.memories: Dict[str, MemoryItem] = {}

    def add_memory(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Inserts a new high-signal string and metadata tags into M_t.
        """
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


class ContextManager:
    """
    Short-Term Memory (STM) manager operating over active prompt context C_t.
    """

    @staticmethod
    def filter_context(history_messages: List[Dict[str, Any]], criteria: str) -> Tuple[List[Dict[str, Any]], int]:
        """
        Scans active context C_t and purges messages containing semantic/textual matches to criteria.
        Retains system prompt (index 0).
        """
        if not history_messages or len(history_messages) <= 1:
            return history_messages, 0

        criteria_lower = criteria.lower().strip()
        system_msg = history_messages[0]
        dialogue = history_messages[1:]

        filtered_dialogue = []
        removed_count = 0

        for msg in dialogue:
            content_text = ""
            if isinstance(msg.get("content"), list):
                content_text = " ".join([c.get("text", "") for c in msg["content"] if isinstance(c, dict)])
            elif isinstance(msg.get("content"), str):
                content_text = msg["content"]

            if criteria_lower in content_text.lower():
                removed_count += 1
            else:
                filtered_dialogue.append(msg)

        new_history = [system_msg] + filtered_dialogue
        return new_history, removed_count

    @staticmethod
    def summary_context(
        history_messages: List[Dict[str, Any]],
        span: str = "all",
        summary_text: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Compresses a specified range of dialogue history into a concise summary,
        reclaiming context window tokens.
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

        # Generate a condensed text representation of summarized history
        if summary_text is None:
            condensed_lines = []
            for msg in to_summarize:
                role = msg.get("role", "user")
                content_str = ""
                if isinstance(msg.get("content"), list):
                    content_str = " ".join([c.get("text", "") for c in msg["content"] if isinstance(c, dict)])
                else:
                    content_str = str(msg.get("content", ""))
                # Compress line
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
