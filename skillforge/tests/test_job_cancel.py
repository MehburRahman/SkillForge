"""The Stop button: queued jobs cancel at once, running jobs stop at their next step
(including mid-answer from the model), and saved progress is kept."""
import threading
import time

from api.jobs import JobManager, JobStore, TERMINAL
from src import cancellation
from src.agents.llm_client import LLMClient


def wait_for(store, job_id, statuses, seconds=5):
    deadline = time.monotonic() + seconds
    while store.get(job_id)["status"] not in statuses and time.monotonic() < deadline:
        time.sleep(0.01)
    return store.get(job_id)


def test_running_job_stops_at_its_next_step_and_keeps_its_draft(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    started, release, finished = threading.Event(), threading.Event(), []

    def execute(kind, payload, emit):
        if payload.get("name") == "next":
            finished.append("next")
            return {"status": "ok"}
        emit("stage", {"stage": "draft_ready", "code": "print(1)"})
        started.set()
        release.wait(5)
        emit("stage", {"stage": "evaluation"})      # the stop takes effect here
        finished.append("first")
        return {"status": "ok"}

    manager = JobManager(store, execute)
    manager.start()
    try:
        first = manager.submit("solve", {"name": "first"})
        queued = manager.submit("solve", {"name": "queued"})
        assert started.wait(5)
        assert manager.cancel(queued["job_id"])["status"] == "cancelled"     # never starts
        manager.cancel(first["job_id"])
        assert any(e["event"] == "stop_requested" for e in store.events(first["job_id"]))
        release.set()
        job = wait_for(store, first["job_id"], TERMINAL)
        assert job["status"] == "cancelled" and job["error"] == "Stopped by user."
        assert job["draft_code"] == "print(1)" and finished == []
        nxt = manager.submit("solve", {"name": "next"})
        assert wait_for(store, nxt["job_id"], TERMINAL)["status"] == "completed"
        assert finished == ["next"] and store.get(queued["job_id"])["status"] == "cancelled"
    finally:
        manager.stop()
    assert not cancellation.active()


def test_cancelling_a_finished_or_unknown_job_changes_nothing(tmp_path):
    store = JobStore(tmp_path / "jobs.sqlite3")
    manager = JobManager(store, lambda *args: {"status": "ok"})
    manager.start()
    try:
        job = manager.submit("solve", {})
        assert wait_for(store, job["job_id"], TERMINAL)["status"] == "completed"
        assert manager.cancel(job["job_id"])["status"] == "completed"
        assert manager.cancel("no-such-job") is None
    finally:
        manager.stop()


class StreamingBackend:
    """Answers one chunk at a time, like Ollama with stream=True."""

    def __init__(self, chunks=50):
        self.chunks, self.sent, self.closed, self.streamed = chunks, 0, False, None

    def chat(self, stream=False, **request):
        self.streamed = stream
        if not stream:
            return {"message": {"content": "whole"}, "eval_count": 1, "done_reason": "stop"}

        def generate():
            try:
                for index in range(self.chunks):
                    self.sent += 1
                    if index == 2:
                        cancellation.request_stop()        # the user presses Stop mid-answer
                    yield {"message": {"content": "x"}, "done": index == self.chunks - 1,
                           "eval_count": self.sent, "done_reason": "stop"}
            finally:
                self.closed = True
        return generate()


def client_with(backend):
    client = LLMClient("qwen2.5-coder:7b")
    client._backend, client._unload_after_call = backend, False
    return client


def test_a_model_answer_is_cut_off_mid_stream_and_the_connection_closed():
    backend = StreamingBackend()
    try:
        with cancellation.stoppable():
            client_with(backend).generate("long answer")
    except cancellation.JobCancelled:
        pass
    else:
        raise AssertionError("the job was not stopped")
    assert backend.streamed and backend.closed and backend.sent == 3      # stopped on the chunk where Stop was pressed, not all 50


def test_streamed_and_single_answers_are_the_same_text():
    backend = StreamingBackend(chunks=3)
    with cancellation.stoppable() as signal:
        signal.set = lambda: None                  # keep this job running
        assert client_with(backend).generate("short") == "xxx"
    backend = StreamingBackend()
    assert client_with(backend).generate("outside a job") == "whole" and backend.streamed is False
