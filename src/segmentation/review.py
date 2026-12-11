"""Loopback-only manual polygon annotation and immutable verified references."""

import io
import json
import os
import secrets
import tempfile
from datetime import UTC, datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from random import Random
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from ..data.evidence import srgb
from ..data.manifest import bundle
from ..schema import canonical, file_hash, fingerprint
from .benchmark import checked_prediction, read_mask, recipe
from .cohort import cohort, oriented
from .methods import METHODS


def rasterize(regions, size, base=None):
    w, h = size
    if not isinstance(regions, list) or len(regions) > 1000 or (base is None and not regions):
        raise ValueError("draw at least one foreground contour")
    result = np.zeros((h, w), np.uint8) if base is None else base.astype("uint8").copy()
    if result.shape != (h, w):
        raise ValueError("candidate and image dimensions differ")
    for region in regions:
        points = np.asarray(region["points"], float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or not 3 <= len(points) <= 50000
            or not np.isfinite(points).all()
            or (points < 0).any()
            or (points > 1).any()
            or region["mode"] not in ("include", "exclude")
        ):
            raise ValueError("invalid normalized polygon")
        pixels = np.rint(points * [w - 1, h - 1]).astype(np.int32)
        if cv2.contourArea(pixels) < 1:
            raise ValueError("degenerate contour")
        cv2.fillPoly(result, [pixels], int(region["mode"] == "include"))
    if not result.any() or result.all():
        raise ValueError("reference must distinguish specimen and background")
    return result.astype(bool)


def confirm(directory, case, cohort_id, size, payload, candidate=None):
    reviewer = payload["reviewer"].strip()
    if not reviewer or len(reviewer) > 100 or payload.get("verified") is not True:
        raise ValueError("reviewer identification and explicit human verification required")
    if payload.get("id") != case["id"] or payload.get("cohort") != cohort_id:
        raise ValueError("reference case or benchmark mismatch")
    mask = rasterize(payload["regions"], size, None if candidate is None else read_mask(candidate))
    if bool(payload.get("candidate")) != (candidate is not None):
        raise ValueError("candidate provenance is required")

    with bundle(directory) as tmp:
        Image.fromarray(mask).save(tmp / "mask.png")
        if candidate is not None:
            (tmp / "base.png").write_bytes(candidate.read_bytes())
        record = {
            "schema": 1,
            "source": "human_reviewed_candidate" if candidate else "manual_polygon",
            "candidate": payload.get("candidate"),
            "candidate_sha256": file_hash(tmp / "base.png") if candidate else None,
            "rejected": payload.get("rejected", []),
            "reviewer": reviewer,
            "verified": True,
            "reviewed_at": datetime.now(UTC).isoformat(),
            "id": case["id"],
            "role": case["role"],
            "raw_sha256": case["raw_sha256"],
            "cohort": cohort_id,
            "size": size,
            "regions": payload["regions"],
            "mask_sha256": file_hash(tmp / "mask.png"),
        }
        (tmp / "review.json").write_text(canonical(record))


def reference(directory, case, cohort_id, size):
    path = directory / "review.json"
    if not path.exists():
        raise ValueError("human reference outstanding: " + case["id"])
    record = json.loads(path.read_text())
    if (
        record["verified"] is not True
        or record["source"] not in ("manual_polygon", "human_reviewed_candidate")
        or not record["reviewer"].strip()
        or record["raw_sha256"] != case["raw_sha256"]
        or record["role"] != case["role"]
        or record["id"] != case["id"]
        or record["cohort"] != cohort_id
        or list(size) != record["size"]
        or file_hash(directory / "mask.png") != record["mask_sha256"]
    ):
        raise ValueError("incompatible reference")
    with Image.open(directory / "mask.png") as raw:
        mask = np.asarray(raw.convert("L")) != 0
    base = None
    if record["source"] == "human_reviewed_candidate":
        if file_hash(directory / "base.png") != record["candidate_sha256"]:
            raise ValueError("reviewed starting mask changed")
        base = read_mask(directory / "base.png")
    if not np.array_equal(mask, rasterize(record["regions"], size, base)):
        raise ValueError("reference differs from reviewed contours")
    return mask, fingerprint(record)


def serve(root, port):
    pool, index, base = cohort(root)
    cases = {c["id"]: c for c in index["cases"]}
    nonce = secrets.token_urlsafe(32)
    refroot = base / "references"
    version = recipe()
    preds = base / "predictions" / version
    drafts = base / "drafts"
    drafts.mkdir(exist_ok=True)

    def order(sid):
        sequence = list(METHODS)
        Random(sid).shuffle(sequence)
        return sequence

    def candidate_path(sid, slot):
        choices = order(sid)
        if slot not in list("ABCDE"):
            raise ValueError("invalid candidate")
        return preds / sid / (choices[ord(slot) - 65] + ".png")

    @lru_cache(maxsize=1)
    def photo(sid):
        if sid not in cases:
            raise ValueError("unknown annotation case")
        return srgb(oriented(root, pool[sid]))

    def size_for(sid):
        image = photo(sid)
        thumb = image.copy()
        thumb.thumbnail((1024, 1024))
        return thumb.size

    from threading import Lock

    draft_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, mime="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != self.server.authority:
                self.send_error(403)
                return
            route = urlsplit(self.path).path
            if route == "/":
                self.reply(
                    (root / "tools/annotate.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif route == "/queue":
                self.reply(
                    canonical(
                        {
                            "cohort": index["fingerprint"],
                            "token": nonce,
                            "cases": [
                                {
                                    "id": c["id"],
                                    "role": c["role"],
                                    "done": (refroot / c["id"] / "review.json").is_file(),
                                }
                                for c in index["cases"]
                            ],
                        }
                    ).encode()
                )
            elif route.startswith("/case/") and route[6:] in cases:
                sid = route[6:]
                ready = (preds / sid / "meta.json").exists()
                draft = drafts / (sid + ".json")
                available = []
                if ready:
                    info = checked_prediction(preds / sid, pool[sid]["sha256"])
                    available = [
                        chr(65 + j)
                        for j, m in enumerate(order(sid))
                        if info["methods"][m]["pixels"]
                    ]
                self.reply(
                    canonical(
                        {
                            "available": available,
                            "ready": ready,
                            "draft": json.loads(draft.read_text()) if draft.exists() else None,
                        }
                    ).encode()
                )
            elif route.startswith("/mask/"):
                parts = route.split("/")
                if len(parts) != 4 or parts[2] not in cases or parts[3] not in list("ABCDE"):
                    self.send_error(404)
                    return
                path = candidate_path(parts[2], parts[3])
                if not path.exists():
                    self.send_error(404)
                    return
                self.reply(path.read_bytes(), "image/png")
            elif route.startswith("/image/") and route[7:] in cases:
                image = photo(route[7:])
                out = io.BytesIO()
                image.save(out, format="PNG", compress_level=1)
                self.reply(out.getvalue(), "image/png")
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.path not in ("/confirm", "/draft")
                or self.headers.get("Host") != self.server.authority
                or self.headers.get("Origin") != "http://" + self.server.authority
                or self.headers.get("X-Review-Token") != nonce
            ):
                self.send_error(403)
                return
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 4_000_000:
                    raise ValueError("review record exceeds size limit")
                payload = json.loads(self.rfile.read(length))
                c = cases[payload["id"]]
                if payload.get("cohort") != index["fingerprint"]:
                    raise ValueError("incompatible annotation session")
                if self.path == "/draft":
                    # Ignore stale autosaves from overlapping browser requests.
                    dest = drafts / (c["id"] + ".json")
                    with draft_lock:
                        old = json.loads(dest.read_text()) if dest.exists() else {}
                        if payload.get("revision", 0) >= old.get("revision", 0):
                            with tempfile.NamedTemporaryFile(
                                mode="w", dir=drafts, delete=False
                            ) as f:
                                f.write(canonical(payload))
                            os.replace(f.name, dest)
                else:
                    slot = payload.get("slot")
                    path = candidate_path(c["id"], slot) if slot else None
                    if path:
                        checked_prediction(preds / c["id"], pool[c["id"]]["sha256"])
                    payload["candidate"] = order(c["id"])[ord(slot) - 65] if path else None
                    confirm(
                        refroot / c["id"], c, index["fingerprint"], size_for(c["id"]), payload, path
                    )
                self.reply(b'{"saved":true}')
            except (KeyError, TypeError, ValueError, OSError) as exc:
                self.reply(canonical({"error": str(exc)}).encode(), status=400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.authority = f"127.0.0.1:{server.server_port}"
        print("Open http://" + server.authority + " on this workstation.", flush=True)
        server.serve_forever()
