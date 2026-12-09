import logging
import queue
import threading
from collections.abc import Callable, Iterator
from typing import Literal

from pydantic import BaseModel, SerializeAsAny

from src.api.messages import failure_reply
from src.errors import IdpError, StreamCancelledError

logger = logging.getLogger(__name__)

NDJSON_MEDIA_TYPE = "application/x-ndjson"


class DeltaEvent(BaseModel):
    type: Literal["delta"] = "delta"
    text: str


class ResetEvent(BaseModel):
    type: Literal["reset"] = "reset"


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    answer: SerializeAsAny[BaseModel]


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


StreamEvent = DeltaEvent | ResetEvent | DoneEvent | ErrorEvent


class QueueSink:
    def __init__(self) -> None:
        self.events: queue.Queue[StreamEvent | None] = queue.Queue()
        self.reader_left = threading.Event()

    def text(self, delta: str) -> None:
        self.events.put(DeltaEvent(text=delta))

    def reset(self) -> None:
        self.events.put(ResetEvent())

    def cancelled(self) -> bool:
        return self.reader_left.is_set()


StreamWork = Callable[[QueueSink], BaseModel]


def run_work(work: StreamWork, sink: QueueSink) -> None:
    try:
        sink.events.put(DoneEvent(answer=work(sink)))
    except StreamCancelledError as error:
        logger.info("Streamed answer stopped: %s", error)
    except IdpError as error:
        logger.error("Streamed answer failed: %s", error)
        sink.events.put(ErrorEvent(message=failure_reply(error)[1]))
    except Exception as error:
        logger.exception("Streamed answer failed")
        sink.events.put(ErrorEvent(message=failure_reply(error)[1]))
    finally:
        sink.events.put(None)


def ndjson_events(work: StreamWork) -> Iterator[str]:
    sink = QueueSink()
    threading.Thread(target=run_work, args=(work, sink), daemon=True).start()
    try:
        while (event := sink.events.get()) is not None:
            yield event.model_dump_json() + "\n"
    finally:
        sink.reader_left.set()
