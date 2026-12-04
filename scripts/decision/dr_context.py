"""What each request of a recorded Pi run carries under each context setting, offline: no model, no simulation
(scripts/decision_replay.py context).

The requests are rebuilt by dr_requests.rebuild in the setting asked for ("baseline": pi_context.js's batched image
retention; "vnext": pi_context_vnext.js, ORA's Context vNext), from the run's own session: the same messages and
replies, only what the requests carry of them differs. Per request:

- bytes: the body as Pi would send it (JSON.stringify), and its estimated tokens: the text's bytes (the body less its
  images' data URLs) over 3, plus each image's tokens, max(184, ceil(w * h / 784)) (ORA's estimator, vnext measure.ts
  estimateTokens and imageTokens; it overestimates DeepSeek's count of this harness's text by about a fifth);
- prefix: how many leading messages equal the previous request's (the model proxy's message hashes), and whether that
  is all of them (kept: the request only appends to the previous one);
- uncached: the bytes and estimated tokens from the first message that differs on (the whole body for the first
  request), what a prefix cache that kept the previous request would have to compute;
- what changed it: pi_context.js's cutoff move (prune), or vnext's event (age, retire, guard) with the exchanges it
  aged or folded;
- for the run's own setting, the model proxy's prompt and cached tokens as recorded.

Standard library only.
"""
from __future__ import annotations

import base64
import math

import dr_requests as R

BYTES_PER_TOKEN = 3                                      # vnext-keep.json bytes_per_token


def image_size(url: str) -> tuple:
    """(w, h) of a base64 data URL's PNG (IHDR) or JPEG (first frame header); (0, 0) otherwise."""
    if not isinstance(url, str) or ";base64," not in url:
        return 0, 0
    data = base64.b64decode(url.split(";base64,", 1)[1][:32] + "==")
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:2] == b"\xff\xd8":
        data = base64.b64decode(url.split(";base64,", 1)[1])
        at = 2
        while at + 3 < len(data) and data[at] == 0xFF:
            marker = data[at + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                at += 2
                continue
            if marker in (0xD9, 0xDA):
                break
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC) and at + 8 < len(data):
                return int.from_bytes(data[at + 7:at + 9], "big"), int.from_bytes(data[at + 5:at + 7], "big")
            at += 2 + int.from_bytes(data[at + 2:at + 4], "big")
    return 0, 0


def image_tokens(w: int, h: int) -> int:
    return max(184, math.ceil(w * h / 784))


def _images(message: dict) -> list:
    return [c["image_url"]["url"] for c in (message.get("content") if isinstance(message.get("content"), list) else [])
            if isinstance(c, dict) and c.get("type") == "image_url"]


def weigh(message: dict, sizes: dict) -> tuple:
    """(bytes, estimated tokens) of one body message; sizes caches image sizes by URL."""
    raw = len(R.js_dumps(message).encode())
    urls = _images(message)
    image_bytes = sum(len(u.encode()) for u in urls)
    tokens = 0
    for u in urls:
        if u not in sizes:
            sizes[u] = image_tokens(*image_size(u))
        tokens += sizes[u]
    return raw, (raw - image_bytes) / BYTES_PER_TOKEN, tokens


def requests(run: str, setting: str) -> list:
    """One row per request of the run, rebuilt in `setting` (dr_requests.SETTINGS)."""
    own = R.context_setting(run)
    recs = R.chat_records(run) if setting == own else []
    rows, previous, sizes = [], None, {}
    for k, body, info in R.rebuild(run, context=setting):
        raw = R.body_bytes(body)
        msgs = body.get("messages") or []
        hashes = R.message_hashes(body)
        weights = [weigh(m, sizes) for m in msgs]
        image_bytes = sum(len(u.encode()) for m in msgs for u in _images(m))
        est = math.ceil((len(raw) - image_bytes) / BYTES_PER_TOKEN) + sum(w[2] for w in weights)
        if previous is None:
            same, kept = 0, None
            unc_bytes, unc_tokens = len(raw), est
        else:
            same = next((n for n, (x, y) in enumerate(zip(previous, hashes)) if x != y),
                        min(len(previous), len(hashes)))
            kept = same == len(previous)
            unc_bytes = sum(w[0] for w in weights[same:])
            unc_tokens = math.ceil(sum(w[1] for w in weights[same:])) + sum(w[2] for w in weights[same:])
        previous = hashes
        ctx = info.get("context") or {}
        ev = ctx.get("event")
        change = ({"prune": {k_: info["prune"][k_] for k_ in ("images", "removed", "newly_removed")}}
                  if info.get("prune") else
                  {"event": {"kind": ev["kind"], "aged": len(ev.get("aged") or []),
                             "folded": len(ev.get("folded") or []),
                             "exchanges": f"{min(ev['aged'])}-{max(ev['aged'])}" if ev.get("aged") else None}}
                  if ev else {})
        rec = recs[k] if k < len(recs) else {}
        usage = rec.get("usage") or {}
        rows.append({"k": k, "bytes": len(raw), "est_tokens": est, "messages": len(msgs), "images": R.image_count(body),
                     "same": same, "kept": kept, "uncached_bytes": unc_bytes, "uncached_est_tokens": unc_tokens,
                     **change, **({"rec_prompt": usage.get("prompt_tokens"),
                                   "rec_cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}
                                  if rec else {}),
                     **({"provider_tokens_used": info["usage"]["used"]} if info.get("usage") else {})})
    return rows


def summary(rows: list) -> dict:
    recorded = [r for r in rows if r.get("rec_prompt") is not None]
    return {"requests": len(rows), "bytes": sum(r["bytes"] for r in rows), "max_bytes": max(r["bytes"] for r in rows),
            "est_tokens": sum(r["est_tokens"] for r in rows), "last_est_tokens": rows[-1]["est_tokens"],
            "prefix_breaks": [r["k"] for r in rows if r["kept"] is False],
            "uncached_bytes": sum(r["uncached_bytes"] for r in rows),
            "uncached_est_tokens": sum(r["uncached_est_tokens"] for r in rows),
            **({"rec_prompt": sum(r["rec_prompt"] for r in recorded),
                "rec_uncached": sum(r["rec_prompt"] - (r["rec_cached"] or 0) for r in recorded)} if recorded else {})}
