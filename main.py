import asyncio
import csv
import io
import json
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Form, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from pipeline import run_pipeline

load_dotenv()

app = FastAPI(title="Stuck Role Radar API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to Vercel domain after frontend is deployed
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


def _parse_companies_csv(raw: bytes) -> list[dict]:
    text = raw.decode("utf-8-sig").strip()
    reader = csv.DictReader(io.StringIO(text))

    # Normalise header names to lowercase/stripped so minor variations don't break it
    rows = []
    for row in reader:
        normalised = {k.strip().lower(): v.strip() for k, v in row.items()}

        # Accept common header variants
        name = (
            normalised.get("company name")
            or normalised.get("company_name")
            or normalised.get("name")
            or ""
        )
        website = (
            normalised.get("company website")
            or normalised.get("company_website")
            or normalised.get("website")
            or ""
        )
        linkedin_url = (
            normalised.get("company linkedin url")
            or normalised.get("company linkedin")
            or normalised.get("company_linkedin_url")
            or normalised.get("linkedin url")
            or normalised.get("linkedin")
            or ""
        )

        if linkedin_url:  # only include rows that have a LinkedIn URL
            rows.append({"name": name, "website": website, "linkedin_url": linkedin_url})

    return rows


@app.post("/api/scan")
async def scan(
    apify_key: str = Form(...),
    job_title: str = Form(...),
    companies_csv: UploadFile = File(...),
):
    raw = await companies_csv.read()
    try:
        companies = _parse_companies_csv(raw)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Couldn't read your CSV. Make sure it has columns: Company Name, Company Website, Company LinkedIn URL.",
        )

    if not companies:
        raise HTTPException(
            status_code=400,
            detail="No valid companies found in your CSV. Each row needs a Company LinkedIn URL.",
        )

    if not apify_key.strip():
        raise HTTPException(status_code=400, detail="Please provide your Apify API key.")

    if not job_title.strip():
        raise HTTPException(status_code=400, detail="Please enter a job title to search.")

    queue: asyncio.Queue = asyncio.Queue()

    async def pipeline_worker():
        async def progress(msg: str):
            await queue.put({"type": "progress", "message": msg})

        try:
            results = await run_pipeline(
                apify_key=apify_key.strip(),
                companies=companies,
                job_title=job_title.strip(),
                progress=progress,
            )
            await queue.put({"type": "result", "data": results})
        except ValueError as e:
            # User-facing errors (bad API key, etc.)
            await queue.put({"type": "error", "message": str(e)})
        except TimeoutError as e:
            await queue.put({"type": "error", "message": str(e)})
        except Exception as e:
            await queue.put({
                "type": "error",
                "message": "Something went wrong during the search. Please try again.",
            })
        finally:
            await queue.put(None)  # sentinel — tells the generator to stop

    asyncio.create_task(pipeline_worker())

    async def event_stream():
        while True:
            event = await queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable Nginx buffering on Railway
        },
    )
