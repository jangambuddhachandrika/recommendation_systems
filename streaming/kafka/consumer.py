"""
Kafka event consumer for real-time interaction processing.
Consumes user interaction events and updates feature store & model state.
"""
import asyncio
import json
from typing import Callable, Optional
from shared.config import settings
import logging

logger = logging.getLogger(__name__)


class KafkaEventConsumer:
    """
    Async Kafka consumer for processing user interaction events.
    Supports pluggable event handlers.
    """

    def __init__(self, topic: str = None, group_id: str = None):
        self.topic = topic or settings.KAFKA_TOPIC_INTERACTIONS
        self.group_id = group_id or settings.KAFKA_CONSUMER_GROUP
        self._consumer = None
        self._available = False
        self._handlers: list[Callable] = []
        self._running = False

    def register_handler(self, handler: Callable) -> None:
        """Register an async event handler: async def handler(event: dict) -> None"""
        self._handlers.append(handler)

    async def start(self) -> None:
        try:
            from aiokafka import AIOKafkaConsumer
            self._consumer = AIOKafkaConsumer(
                self.topic,
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
                group_id=self.group_id,
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                auto_offset_reset="earliest",
                enable_auto_commit=True,
            )
            await self._consumer.start()
            self._available = True
            logger.info(f"Kafka consumer started: topic={self.topic}, group={self.group_id}")
        except Exception as e:
            logger.warning(f"Kafka unavailable for consumer: {e}")
            self._available = False

    async def stop(self) -> None:
        self._running = False
        if self._consumer and self._available:
            await self._consumer.stop()

    async def consume(self) -> None:
        """Main consume loop. Run as a background task."""
        if not self._available or not self._consumer:
            logger.warning("Kafka consumer not available, skipping consume loop")
            return

        self._running = True
        logger.info("Kafka consume loop started")
        try:
            async for message in self._consumer:
                if not self._running:
                    break
                event = message.value
                for handler in self._handlers:
                    try:
                        await handler(event)
                    except Exception as e:
                        logger.error(f"Event handler error: {e}")
        except Exception as e:
            logger.error(f"Kafka consume loop error: {e}")
        finally:
            logger.info("Kafka consume loop ended")
