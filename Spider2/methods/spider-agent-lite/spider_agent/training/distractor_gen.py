import random
import logging
import json
from typing import List, Dict, Any, Optional
from spider_agent.agent.models import call_llm

logger = logging.getLogger("spider_agent.distractor_gen")

DISTRACTOR_PROMPT_TEMPLATE = """You are DISTRACTORGEN, an external noise generator for AI Agent context window testing.
Generate {num_distractors} short, realistic user-style utterances conditioned on the domain of target query: "{target_query}".

CRITICAL CONSTRAINTS:
(i) ZERO SHARED ENTITIES: Do NOT include any shared entities, table names, column names, or key concepts present in the target query.
(ii) CONVERSATIONAL PLAUSIBILITY: The utterances must resemble natural user dialogue turns or side inquiries (e.g. asking for unrelated SQL syntax, database configuration tips, or unrelated data log reviews).
(iii) TOPICAL DIVERSITY: Each utterance must cover a completely distinct topic (e.g. topic 1: weather logs, topic 2: moving average SQL, topic 3: web server timeout debugging, topic 4: graph database indexing).

Output strictly a JSON array of strings containing the generated distractor utterances, e.g.:
[
  "Hey, what is the default timeout parameter for PostgreSQL connection pools?",
  "Could you check this error log: 2023-09-01 12:00:00 [ERROR] Out of memory in JVM heap",
  ...
]
"""

FALLBACK_DISTRACTOR_TEMPLATES = [
    {
        "role": "user",
        "content": "Can you check the weather prediction table `weather_stations_hourly` in project `noaa_weather` for precipitation trends in 2019?"
    },
    {
        "role": "assistant",
        "content": "Thought: I will examine the schema for `weather_stations_hourly`.\n\nAction: Bash(code=\"echo 'CREATE TABLE noaa_weather.weather_stations_hourly (station_id STRING, temp_c FLOAT64, precip_mm FLOAT64, recorded_at TIMESTAMP);'\")"
    },
    {
        "role": "user",
        "content": "Observation: CREATE TABLE noaa_weather.weather_stations_hourly (station_id STRING, temp_c FLOAT64, precip_mm FLOAT64, recorded_at TIMESTAMP);"
    },
    {
        "role": "user",
        "content": "Hey, by the way, what was the standard SQL syntax for calculating exponential moving average over window functions in Postgres?"
    },
    {
        "role": "assistant",
        "content": "Thought: The user is asking about Postgres window functions.\n\nAction: Bash(code=\"echo 'SELECT val, AVG(val) OVER (ORDER BY t ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) FROM time_series;'\")"
    },
    {
        "role": "user",
        "content": "Observation: SELECT val, AVG(val) OVER (ORDER BY t ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) FROM time_series;"
    },
    {
        "role": "user",
        "content": "Could you also review this unrelated log sample: `2023-10-12 14:02:11 [DEBUG] User session 99281 logged out unexpectedly`?"
    },
    {
        "role": "assistant",
        "content": "Thought: This log indicates an unexpected logout.\n\nAction: Bash(code=\"echo 'Log entry recorded.'\")"
    }
]


class DistractorGenerator:
    """
    DISTRACTORGEN: External generator that prompts an external LLM to generate
    short, user-style utterances conditioned on the target query while being explicitly
    constrained to remain semantically unrelated.
    
    Enforces 3 properties:
    (i) No shared entities or key concepts with target query.
    (ii) Conversational plausibility.
    (iii) Topical diversity.
    """
    def __init__(self, model: str = "gpt-4o-mini", llm_caller: Optional[Any] = None):
        self.model = model
        self.llm_caller = llm_caller

    def generate_distractors(
        self,
        target_query: str = "",
        num_distractors: int = 4,
        topic: str = "general",
        num_turns: Optional[int] = None,
        topic_diversity: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generates distractor turns of realistic, semantically unrelated distractor messages.
        """
        if num_turns is not None:
            num_distractors = num_turns

        distractor_messages = []
        
        # Try dynamic generation via LLM caller if available
        if target_query:
            prompt = DISTRACTOR_PROMPT_TEMPLATE.format(
                num_distractors=num_distractors,
                target_query=target_query
            )
            
            try:
                if self.llm_caller:
                    response_text = self.llm_caller(prompt)
                    status = True
                else:
                    llm_result = call_llm({
                        "model": self.model,
                        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                        "temperature": 0.7
                    })
                    status, response_text = llm_result[0], llm_result[1]

                if status and response_text:
                    cleaned = response_text.strip()
                    if cleaned.startswith("```json"):
                        cleaned = cleaned[7:]
                    if cleaned.startswith("```"):
                        cleaned = cleaned[3:]
                    if cleaned.endswith("```"):
                        cleaned = cleaned[:-3]
                    
                    utterances = json.loads(cleaned.strip())
                    if isinstance(utterances, list) and len(utterances) > 0:
                        for u in utterances[:num_distractors]:
                            distractor_messages.append({
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"{u}"
                                    }
                                ]
                            })
                        logger.info(f"DISTRACTORGEN generated {len(distractor_messages)} LLM distractors for query '{target_query[:30]}...'")
                        return distractor_messages
            except Exception as e:
                logger.warning(f"DISTRACTORGEN LLM generation failed ({e}), falling back to template pool.")

        # Fallback to template pool
        pool = FALLBACK_DISTRACTOR_TEMPLATES.copy()
        random.shuffle(pool)
        selected = pool[:min(num_distractors, len(pool))]
        for item in selected:
            distractor_messages.append({
                "role": item["role"],
                "content": [
                    {
                        "type": "text",
                        "text": f"{item['content']}"
                    }
                ]
            })

        logger.info(f"DISTRACTORGEN provided {len(distractor_messages)} fallback template distractors.")
        return distractor_messages
