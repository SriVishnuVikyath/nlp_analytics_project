"""Collect a balanced arXiv abstract dataset for the Signal Desk capstone.

Uses arXiv's public Atom API and primary category labels. The main sample is
2,000 abstracts (500 per class); the shifted sample is 200 abstracts (50 per
class) from an earlier submission period. No author or account metadata is
stored.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


API_URL = "https://export.arxiv.org/api/query"
CLASSES = ("cs.CL", "cs.CV", "cs.LG", "cs.AI")
SEED = 42
ATOM = "http://www.w3.org/2005/Atom"
ARXIV = "http://arxiv.org/schemas/atom"
OPENSEARCH = "http://a9.com/-/spec/opensearch/1.1/"
USER_AGENT = "SignalDeskCapstone/1.0 (educational dataset collection)"
MIN_REQUEST_INTERVAL_SECONDS = 3.1


def query_page(
    category: str, date_start: str, date_end: str, start: int, count: int
) -> tuple[list[dict[str, str]], int]:
    query = f"cat:{category} AND submittedDate:[{date_start} TO {date_end}]"
    params = {
        "search_query": query,
        "start": str(start),
        "max_results": str(count),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    for attempt in range(4):
        if query_page.last_request is not None:
            elapsed = time.monotonic() - query_page.last_request
            if elapsed < MIN_REQUEST_INTERVAL_SECONDS:
                time.sleep(MIN_REQUEST_INTERVAL_SECONDS - elapsed)
        query_page.last_request = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                payload = response.read()
            break
        except urllib.error.HTTPError as error:
            if error.code == 429 or 500 <= error.code < 600:
                time.sleep(min(30, 3 * (attempt + 1)))
                if attempt < 3:
                    continue
            raise RuntimeError(f"arXiv API request failed with HTTP {error.code}: {url}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"Could not reach arXiv API at {API_URL}: {error}") from error

    root = ET.fromstring(payload)
    total_text = root.findtext(f"{{{OPENSEARCH}}}totalResults") or "0"
    total_results = int(total_text)
    records: list[dict[str, str]] = []
    for entry in root.findall(f"{{{ATOM}}}entry"):
        identifier = (entry.findtext(f"{{{ATOM}}}id") or "").strip().rsplit("/", 1)[-1]
        abstract = " ".join((entry.findtext(f"{{{ATOM}}}summary") or "").split())
        published = (entry.findtext(f"{{{ATOM}}}published") or "").strip()
        primary = entry.find(f"{{{ARXIV}}}primary_category")
        primary_category = primary.attrib.get("term", "") if primary is not None else ""
        if identifier and abstract and published and primary_category == category:
            records.append(
                {
                    "text": abstract,
                    "label": primary_category,
                    "arxiv_id": identifier,
                    "submitted_date": published[:10],
                }
            )
    return records, total_results


query_page.last_request = None  # type: ignore[attr-defined]


def collect_period(category: str, date_start: str, date_end: str, target: int, rng: random.Random) -> list[dict[str, str]]:
    candidates: dict[str, dict[str, str]] = {}
    page_size = 2000 if target == 500 else 500
    total_results = 0
    offset = 0
    while len(candidates) < target:
        page, total_results = query_page(category, date_start, date_end, offset, page_size)
        for row in page:
            candidates.setdefault(row["arxiv_id"], row)
        if len(candidates) >= target:
            break
        offset += page_size
        if offset >= total_results:
            break
    if len(candidates) < target:
        raise RuntimeError(
            f"Only found {len(candidates)} eligible {category} records for "
            f"{date_start[:4]}-{date_end[:4]}; need {target}."
        )
    return rng.sample(list(candidates.values()), target)


def collect() -> tuple[list[dict[str, str]], dict[str, object]]:
    rows: list[dict[str, str]] = []
    counts: dict[str, dict[str, int]] = {}
    for class_index, category in enumerate(CLASSES):
        rng = random.Random(SEED + class_index)
        main = collect_period(category, "202201010000", "202611302359", 500, rng)
        shifted = collect_period(category, "201801010000", "202012312359", 50, rng)
        for split_hint, subset in (("main", main), ("shifted", shifted)):
            rows.extend(
                {
                    **item,
                    "source": "arXiv API (https://export.arxiv.org/api/query)",
                    "split_hint": split_hint,
                }
                for item in subset
            )
        counts[category] = {"main": len(main), "shifted": len(shifted)}
    rng = random.Random(SEED)
    rng.shuffle(rows)
    manifest: dict[str, object] = {
        "source": "arXiv public Atom API",
        "source_url": API_URL,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampling_seed": SEED,
        "sampling_method": "Random sample from API results sorted by submitted date descending.",
        "main_period": "2022-01-01 through 2026-11-30",
        "shifted_period": "2018-01-01 through 2020-12-31",
        "label_definition": "arXiv primary category",
        "text_field": "abstract",
        "class_counts": counts,
        "sampled_date_ranges": {
            split_hint: {
                "earliest": min(row["submitted_date"] for row in rows if row["split_hint"] == split_hint),
                "latest": max(row["submitted_date"] for row in rows if row["split_hint"] == split_hint),
            }
            for split_hint in ("main", "shifted")
        },
        "total_main": sum(values["main"] for values in counts.values()),
        "total_shifted": sum(values["shifted"] for values in counts.values()),
        "personal_data_collected": False,
    }
    return rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
        help="Directory for the CSV and collection manifest.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows, manifest = collect()
    csv_path = args.output_dir / "arxiv_signal_desk.csv"
    manifest_path = args.output_dir / "collection_manifest.json"
    fields = ("text", "label", "arxiv_id", "submitted_date", "source", "split_hint")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} rows to {csv_path}")
    print(f"Saved collection details to {manifest_path}")


if __name__ == "__main__":
    main()
