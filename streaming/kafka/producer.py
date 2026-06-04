"""
Kafka event producer for real-time user interaction streaming.
Publishes events to the user-interactions and user-events topics.
"""
import json
import asyncio
from typing import Dict, Optional
from shared.config import settings
import logging

logger = logging.getLogger(__name__)


class KafkaEventProducer:
    """
    Async Kafka producer wrapper using aiokafka.
    Falls back to no-op if Kafka is unavailable (dev mode).
    """

    def __init__(self):
        self._producer = None
        self._available = False

    async def start(self):
        try:
            from aiokafka import AIOKafkaProducer
            self._producer = AIOKafkaProducer(
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8") if k else None,
                compression_type="gzip",
                max_batch_size=65536,
                linger_ms=10,
            )
            await self._producer.start()
            self._available = True
            logger.info(f"Kafka producer connected to {settings.KAFKA_BOOTSTRAP_SERVERS}")
        except Exception as e:
            logger.warning(f"Kafka unavailable, events will not be streamed: {e}")
            self._available = False

    async def stop(self):
        if self._producer and self._available:
            await self._producer.stop()

    async def send_event(
        self,
        event: Dict,
        topic: str = None,
        key: Optional[str] = None,
    ) -> None:
        """
        Send a user interaction event to Kafka.
        key defaults to user_id for partition locality.
        """
        if not self._available or not self._producer:
            logger.debug(f"Kafka unavailable, dropping event: {event.get('interaction_type')}")
            return

        topic = topic or settings.KAFKA_TOPIC_INTERACTIONS
        event_key = key or event.get("user_id")

        try:
            await self._producer.send_and_wait(topic, value=event, key=event_key)
            logger.debug(f"Event sent to {topic}: {event.get('interaction_type')}")
        except Exception as e:
            logger.error(f"Failed to send Kafka event: {e}")

    async def send_recommendation_event(self, user_id: str, item_ids: list, algorithm: str) -> None:
        """Record that recommendations were served to a user (for CTR tracking)."""
        event = {
            "event_type": "recommendation_served",
            "user_id": user_id,
            "item_ids": item_ids,
            "algorithm": algorithm,
        }
        await self.send_event(event, topic=settings.KAFKA_TOPIC_EVENTS, key=user_id)
