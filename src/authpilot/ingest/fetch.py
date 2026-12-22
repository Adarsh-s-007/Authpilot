"""Download policy documents and pin them by hash in the corpus lock file."""

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx

from authpilot.ingest.manifest import Manifest, SourceDocument

USER_AGENT = "authpilot-ingest/0.1"


def read_lock(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def content_digest(doc: SourceDocument, body: bytes) -> str:
    """Hash the policy itself. CMS wraps it in an envelope that can change between calls."""
    if not doc.is_pdf:
        body = json.dumps(json.loads(body)["data"], sort_keys=True).encode()
    return hashlib.sha256(body).hexdigest()


def fetch_corpus(
    manifest: Manifest,
    raw_dir: Path,
    lock_path: Path,
    *,
    client: httpx.Client | None = None,
    force: bool = False,
    delay_s: float = 1.0,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Fetch missing documents. Returns the keys whose content differs from the lock file.

    A changed hash means the source was revised, so the golden labels that cite it need review.
    The new hash is written to the lock, which makes the change visible in code review.
    """
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True
    )
    lock = read_lock(lock_path)
    changed: list[str] = []
    for doc in manifest.documents:
        path = doc.raw_path(raw_dir)
        if path.exists() and not force:
            body = path.read_bytes()
        else:
            log(f"fetch  {doc.key}")
            response = client.get(doc.policy.source_url)
            response.raise_for_status()
            body = response.content
            if doc.is_pdf and not body.startswith(b"%PDF"):
                raise ValueError(f"{doc.key}: {doc.policy.source_url} did not return a PDF")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            time.sleep(delay_s)
        digest = content_digest(doc, body)
        locked = lock.get(doc.key)
        if locked and locked["sha256"] == digest:
            continue
        if locked:
            changed.append(doc.key)
        lock[doc.key] = {
            "sha256": digest,
            "bytes": len(body),
            "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "source_url": doc.policy.source_url,
        }
    keys = {doc.key for doc in manifest.documents}
    lock = {key: value for key, value in sorted(lock.items()) if key in keys}
    if lock != read_lock(lock_path):
        try:
            lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        except PermissionError:
            # The container image ships a read-only lock. The caller still reports what changed.
            log(f"{lock_path} is read-only. Run `authpilot fetch` in the project to update it.")
    return changed
