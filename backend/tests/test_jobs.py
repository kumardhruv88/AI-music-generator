import pytest
from pydantic import BaseModel

from automix.db import Database
from automix.errors import AppError
from automix.jobs import JobService, JobStatus


class Params(BaseModel):
    n: int = 1


class Out(BaseModel):
    client_id: str | None
    n: int


@pytest.fixture
def jobs(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'jobs.sqlite'}")
    db.create_all()
    service = JobService(db, workers=1)
    yield service
    service.shutdown()


def test_handler_sees_the_submitting_client(jobs):
    jobs.register("echo", Params, lambda p, ctx: Out(client_id=ctx.client_id, n=p.n))
    job = jobs.wait(jobs.submit("echo", {"n": 3}, client_id="user-7").id, timeout_s=5)
    assert job.status == JobStatus.SUCCEEDED
    assert job.result == {"client_id": "user-7", "n": 3}


def test_precheck_rejects_before_the_job_is_queued(jobs):
    ran = []

    def precheck(params, client_id):
        if client_id != "owner":
            raise AppError("not yours", code="VOICE_NOT_FOUND", status_code=404)

    jobs.register("guarded", Params, lambda p, ctx: ran.append(1) or Out(client_id=None, n=1),
                  precheck=precheck)
    with pytest.raises(AppError) as exc:
        jobs.submit("guarded", {}, client_id="intruder")
    assert exc.value.status_code == 404 and not ran
    assert jobs.wait(jobs.submit("guarded", {}, client_id="owner").id, 5).status == \
        JobStatus.SUCCEEDED
