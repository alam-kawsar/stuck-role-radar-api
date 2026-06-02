import os
import json
import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-4o-mini"
MAX_JD_CHARS = 3000  # truncate JDs to keep costs low


def _get_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("OpenRouter API key not configured on the server.")
    return key


async def get_hiring_priority(jd_text: str, job_title: str) -> tuple[str, str]:
    prompt = f"""You are helping a recruiter identify high-priority hiring pain.

Job Title: {job_title}
Job Description (excerpt):
{jd_text[:MAX_JD_CHARS]}

Is this a high-priority, urgent hire? Consider signals like: leadership/exec role, replacing someone critical, niche skill requirements, or language suggesting urgency.

Respond with EXACTLY this format (no other text):
PRIORITY: Yes
REASON: One sentence explaining the urgency signal."""

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {_get_key()}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 100,
                "temperature": 0.1,
            },
        )
        resp.raise_for_status()

    content = resp.json()["choices"][0]["message"]["content"].strip()

    priority = "Unknown"
    reason = ""
    for line in content.splitlines():
        if line.startswith("PRIORITY:"):
            raw = line.replace("PRIORITY:", "").strip()
            priority = "Yes" if "yes" in raw.lower() else "No"
        elif line.startswith("REASON:"):
            reason = line.replace("REASON:", "").strip()

    return priority, reason


async def extract_salary_from_jd(jd_text: str) -> tuple[float | None, float | None]:
    prompt = f"""Extract the salary range from this job description. Return ONLY a JSON object, nothing else.
If no salary is mentioned, return: {{"min": null, "max": null}}
If found, return numbers in annual USD: {{"min": 75000, "max": 95000}}

Job Description:
{jd_text[:MAX_JD_CHARS]}"""

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {_get_key()}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 60,
                "temperature": 0,
            },
        )
        resp.raise_for_status()

    content = resp.json()["choices"][0]["message"]["content"].strip()
    try:
        # Strip markdown code fences if present
        content = content.replace("```json", "").replace("```", "").strip()
        data = json.loads(content)
        return data.get("min"), data.get("max")
    except Exception:
        return None, None
