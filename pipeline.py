import asyncio
from datetime import datetime, timedelta, timezone
from typing import Callable, Awaitable

from apify_client import run_harvest_api, run_apimaestro_batch
from openrouter_client import get_hiring_priority, extract_salary_from_jd

Progress = Callable[[str], Awaitable[None]]


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _compute_status(original_listed_at: datetime, listed_at: datetime, today: datetime) -> tuple[int, bool, str]:
    days_open = (today - original_listed_at).days
    is_reposted = (listed_at - original_listed_at) > timedelta(hours=24)

    if days_open < 45 and not is_reposted:
        status = "New"
    elif days_open < 45 and is_reposted:
        status = "Reposted"
    elif days_open >= 45 and not is_reposted:
        status = "Need ATS Check"
    else:
        status = "Stuck + Reposted"

    return days_open, is_reposted, status


def _extract_salary_from_maestro(detail: dict) -> tuple[float | None, float | None]:
    salary_info = detail.get("salary_info") or {}
    min_sal = salary_info.get("min_salary")
    max_sal = salary_info.get("max_salary")
    return min_sal, max_sal


def _normalize_linkedin_url(url: str) -> str:
    url = url.strip()
    if not url.startswith("http"):
        url = "https://" + url
    return url


async def run_pipeline(
    apify_key: str,
    companies: list[dict],  # [{"name": ..., "website": ..., "linkedin_url": ...}]
    job_title: str,
    progress: Progress,
) -> list[dict]:
    today = datetime.now(timezone.utc)

    # Step 1: Run HarvestAPI — one title against all company URLs
    linkedin_urls = [_normalize_linkedin_url(c["linkedin_url"]) for c in companies]
    await progress(f"Searching \"{job_title}\" across {len(companies)} companies...")

    listed_jobs = await run_harvest_api(apify_key, linkedin_urls, [job_title], progress)

    if not listed_jobs:
        await progress("No active job listings found for these companies and titles.")
        return []

    await progress(f"Found {len(listed_jobs)} active job listing(s). Fetching full details now...")

    # Step 2: Run ApiMaestro for all listed jobs (concurrent, 5 at a time)
    maestro_results = await run_apimaestro_batch(apify_key, listed_jobs, progress, concurrency=5)

    await progress(f"Got detailed info for {len(maestro_results)} job(s). Running AI analysis...")

    # Step 3: OpenRouter analysis — run all concurrently
    async def analyze_job(job: dict) -> dict:
        job_id = str(job["id"])
        jd_text = job.get("descriptionText") or ""
        title = job.get("title", "")

        detail = maestro_results.get(job_id, {})
        job_info = detail.get("job_info", {})
        apply_details = detail.get("apply_details", {})

        # Dates from ApiMaestro (more reliable)
        original_listed_at = _parse_dt(job_info.get("original_listed_at"))
        listed_at = _parse_dt(job_info.get("listed_at"))

        # Fallback to HarvestAPI postedDate if ApiMaestro had no detail
        if original_listed_at is None:
            original_listed_at = _parse_dt(job.get("postedDate"))
        if listed_at is None:
            listed_at = _parse_dt(job.get("postedDate"))

        if original_listed_at is None or listed_at is None:
            days_open, is_reposted, status = 0, False, "Unknown"
        else:
            days_open, is_reposted, status = _compute_status(original_listed_at, listed_at, today)

        # Salary: try ApiMaestro first, then extract from JD via LLM
        salary_min, salary_max = _extract_salary_from_maestro(detail)
        if salary_min is None and salary_max is None and jd_text:
            salary_min, salary_max = await extract_salary_from_jd(jd_text)

        # Hiring priority
        if jd_text:
            hiring_priority, priority_reason = await get_hiring_priority(jd_text, title)
        else:
            hiring_priority, priority_reason = "Unknown", ""

        # Location
        location_data = job.get("location") or {}
        location = (
            location_data.get("linkedinText")
            or (location_data.get("parsed") or {}).get("text")
            or ""
        )

        # ATS URL
        apply_method = job.get("applyMethod") or {}
        ats_url = (
            apply_method.get("companyApplyUrl")
            or apply_details.get("application_url")
            or job.get("easyApplyUrl")
            or ""
        )

        # Match company info back from user's CSV by LinkedIn URL
        job_company_li = (job.get("company") or {}).get("linkedinUrl", "")
        matched_company = next(
            (c for c in companies if _normalize_linkedin_url(c["linkedin_url"]).rstrip("/") == job_company_li.rstrip("/")),
            None,
        )

        return {
            "company_name": (job.get("company") or {}).get("name", matched_company["name"] if matched_company else ""),
            "company_website": matched_company["website"] if matched_company else (job.get("company") or {}).get("website", ""),
            "company_linkedin": job_company_li,
            "job_title": title,
            "location": location,
            "applicants": job.get("applicants"),
            "days_open": days_open,
            "is_reposted": is_reposted,
            "status": status,
            "salary_min": salary_min,
            "salary_max": salary_max,
            "hiring_priority": hiring_priority,
            "priority_reason": priority_reason,
            "linkedin_job_url": job.get("linkedinUrl", ""),
            "ats_apply_url": ats_url,
        }

    results = await asyncio.gather(*[analyze_job(j) for j in listed_jobs])

    # Deduplicate by ATS apply URL — same role can appear with different titles
    seen_urls: set[str] = set()
    deduped: list[dict] = []
    for r in results:
        key = r["ats_apply_url"].strip().rstrip("/") if r["ats_apply_url"] else r["linkedin_job_url"]
        if key and key not in seen_urls:
            seen_urls.add(key)
            deduped.append(r)

    dupes_removed = len(results) - len(deduped)
    if dupes_removed:
        await progress(f"Removed {dupes_removed} duplicate role(s) based on apply URL.")
    await progress(f"Done! {len(deduped)} unique job(s) found.")
    return deduped
