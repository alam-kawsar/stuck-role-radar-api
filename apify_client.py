import asyncio
import httpx
from typing import Callable, Awaitable

APIFY_BASE = "https://api.apify.com/v2"
HARVEST_ACTOR = "harvestapi~linkedin-job-search"
MAESTRO_ACTOR = "apimaestro~linkedin-job-detail"

POLL_INTERVAL = 5      # seconds between status checks
HARVEST_TIMEOUT = 180  # max seconds to wait for HarvestAPI run
MAESTRO_TIMEOUT = 90   # max seconds to wait per ApiMaestro run


async def _trigger_run(client: httpx.AsyncClient, token: str, actor: str, input_data: dict) -> str:
    url = f"{APIFY_BASE}/acts/{actor}/runs?token={token}"
    resp = await client.post(url, json=input_data, timeout=30)
    if resp.status_code == 401:
        raise ValueError("Your Apify key doesn't seem to be valid. Please double-check and try again.")
    resp.raise_for_status()
    return resp.json()["data"]["id"]


async def _poll_run(client: httpx.AsyncClient, token: str, run_id: str, timeout: int) -> None:
    url = f"{APIFY_BASE}/actor-runs/{run_id}?token={token}"
    elapsed = 0
    while elapsed < timeout:
        await asyncio.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL
        resp = await client.get(url, timeout=30)
        resp.raise_for_status()
        status = resp.json()["data"]["status"]
        if status == "SUCCEEDED":
            return
        if status in ("FAILED", "ABORTED", "TIMED-OUT", "TIMING-OUT"):
            raise RuntimeError(f"Apify run ended with status: {status}")
    raise TimeoutError("The job search took too long. Try with fewer companies.")


async def _get_dataset(client: httpx.AsyncClient, token: str, run_id: str) -> list:
    url = f"{APIFY_BASE}/actor-runs/{run_id}/dataset/items?token={token}"
    resp = await client.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


async def run_harvest_api(
    token: str,
    company_linkedin_urls: list[str],
    job_titles: list[str],
    progress: Callable[[str], Awaitable[None]],
) -> list[dict]:
    input_data = {
        "company": company_linkedin_urls,
        "jobTitles": job_titles,
        "maxItems": 50,
        "sortBy": "date",
        "geoId": "92000000",  # worldwide
    }

    async with httpx.AsyncClient() as client:
        await progress("Triggering LinkedIn job search...")
        run_id = await _trigger_run(client, token, HARVEST_ACTOR, input_data)

        await progress("Waiting for job search results (this takes 30-90 seconds)...")
        await _poll_run(client, token, run_id, HARVEST_TIMEOUT)

        await progress("Job search complete. Collecting results...")
        items = await _get_dataset(client, token, run_id)

    listed = [j for j in items if j.get("jobState") == "LISTED"]
    return listed


async def run_apimaestro_single(
    client: httpx.AsyncClient,
    token: str,
    job_id: str,
) -> dict | None:
    try:
        run_id = await _trigger_run(client, token, MAESTRO_ACTOR, {"job_id": [str(job_id)]})
        await _poll_run(client, token, run_id, MAESTRO_TIMEOUT)
        items = await _get_dataset(client, token, run_id)
        return items[0] if items else None
    except Exception:
        return None


async def run_apimaestro_batch(
    token: str,
    jobs: list[dict],
    progress: Callable[[str], Awaitable[None]],
    concurrency: int = 5,
) -> dict[str, dict]:
    semaphore = asyncio.Semaphore(concurrency)
    results: dict[str, dict] = {}

    async def fetch_one(job: dict) -> None:
        async with semaphore:
            job_id = str(job["id"])
            detail = await run_apimaestro_single(
                httpx.AsyncClient(), token, job_id
            )
            if detail:
                results[job_id] = detail
            await progress(f"Fetched details for: {job.get('title', job_id)}")

    await asyncio.gather(*[fetch_one(j) for j in jobs])
    return results
