"""Audition one new chapter in isolation and publish only the approved take."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import soundfile as sf

from library_output import digest
from narration import cache_key, narration_chunks, valid_wav
from qwen_staged import cache_status, compact_cache
from sync_text import atomic_text


def _read(path: Path):
    if path.is_symlink():
        raise ValueError(f"Unsafe chapter receipt: {path}")
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Invalid chapter receipt: {path}")
    return value


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def _take_job(root, job, take, body, settings):
    uid = take["id"]
    if not isinstance(uid, str) or not re.fullmatch("[a-f0-9]{32}", uid):
        raise ValueError("Invalid chapter take identifier")
    directory = root / "retakes" / uid
    if directory.is_symlink() or directory.parent.is_symlink():
        raise ValueError("Invalid chapter take directory")
    if not isinstance(take["rules"], dict) or not all(
            k and isinstance(v, str) and v.strip() for k, v in take["rules"].items()):
        raise ValueError("Invalid chapter pronunciation rules")
    rules = {**settings["pronunciations"], **take["rules"]}
    chunks = narration_chunks(body, rules, settings["chunk_chars"], job.paragraph_pause,
                              job.sentence_pause, job.preserve_lines, settings["continuous_context"])
    return replace(job, target=directory / job.target.name, segments=directory / job.segments.name,
                   chunks=chunks, replacements=rules)


def active_jobs(root, jobs, chapters, settings):
    """Use accepted takes on all later renders, including compact cache restores."""
    if (root / "retakes").is_symlink():
        raise ValueError("Invalid retake directory")
    active = _read(root / "retakes" / "active.json")
    for number, take in active.items():
        i = int(number) - 1
        if not 0 <= i < len(jobs) or number != str(i + 1):
            raise ValueError("Invalid chapter in active takes")
        jobs[i] = _take_job(root, jobs[i], take, chapters[i][1], settings)
    return active


def _chapter_hash(job, take):
    # Cover everything needed to hear, audit and later reconstruct this take.
    paths = [job.target]
    for wav, _ in job.waves():
        paths.append(wav)
        tokens = wav.with_suffix(".npz")
        if tokens.exists():
            paths.append(tokens)
    return cache_key({"take": take, "chapter": job.target.name, "files": [digest(p) for p in paths]})


class ChapterRetake:
    def __init__(self, root, index, number, jobs, chapters, settings, active, audio_names):
        self.root = root
        self.index = index
        self.number = str(number)
        self.active = active
        self.receipt = root / "retakes" / f"chapter-{number}.json"
        self.registry = self.receipt.with_name("active.json")
        if _read(root / "settings.json") != settings:
            raise ValueError("No matching book cache. Use the original source and synthesis options.")
        data = _read(index)
        if not data:
            raise ValueError(f"No completed synchronized book at {index}. Use the original output and format.")
        source = data["source"]
        if (source["sha256"] != settings["source"] or source.get("render_key", root.name) != root.name
                or [ch["text"] for ch in data["chapters"]] != [body for _, body in chapters]
                or {a["href"] for a in data["audio"]} != audio_names
                or source.get("chapter_takes", {}) != {n: t["id"] for n, t in active.items()}):
            raise ValueError("Book, source, chapter list or active takes do not match this render.")
        # Older organized books lack a render key. Require a complete matching
        # lossless timeline as well as source, chapter text and audio checksums.
        self.legacy = "render_key" not in source
        rate = settings["sample_rate"]
        if self.legacy:
            for job, chapter in zip(jobs, data["chapters"]):
                if (not valid_wav(job.target, rate) or
                        abs(sf.info(job.target).duration * 1000 - (chapter["end_ms"] - chapter["start_ms"])) > 1):
                    raise ValueError("Cannot verify this legacy edition against the retained chapter WAVs.")
        self.base = digest(index)
        self.audio = data["audio"]
        self.published_titles = [chapter["title"] for chapter in data["chapters"]]
        self.verify_book()
        others = jobs[:number - 1] + jobs[number:]
        if cache_status(others, root, rate)["missing_segments"]:
            raise ValueError("Other chapters lack audio or speech tokens. Refusing to synthesize them.")
        self.pending = _read(self.receipt)
        self.original = jobs[number - 1]
        self.body = chapters[number - 1][1]
        self.settings = settings

    def verify_book(self):
        if digest(self.index) != self.base:
            raise ValueError("Published book changed during chapter regeneration.")
        for item in self.audio:
            audio = self.index.parent / item["href"]
            if audio.is_symlink() or digest(audio) != item["sha256"]:
                raise ValueError(f"Published audio differs from the sync index: {audio}")

    def preview(self, rules):
        # Resume an interrupted attempt. Repeating a completed audition requests
        # a fresh performance, even if chapter text and voice are unchanged.
        self.previous = ticket = self.pending
        if (ticket.get("base") != self.base or "ready" in ticket
                or ticket.get("take", {}).get("rules") != rules):
            ticket = {"base": self.base, "take": {"id": uuid4().hex, "rules": rules}}
        self.pending = ticket
        self.job = _take_job(self.root, self.original, ticket["take"], self.body, self.settings)
        return self.job

    def start(self):
        _write(self.receipt, self.pending)

    def ready(self, preview, *, compactable):
        if digest(preview) != digest(self.job.target):
            raise ValueError("Preview did not match the candidate chapter")
        self.pending["ready"] = _chapter_hash(self.job, self.pending["take"])
        self.pending["compactable"] = compactable
        _write(self.receipt, self.pending)

    def compact_previous(self):
        """A successful reroll supersedes the prior unaccepted audition."""
        old = self.previous
        if (not old.get("compactable") or old.get("base") != self.base
                or old["take"]["id"] == self.pending["take"]["id"]
                or any(t["id"] == old["take"]["id"] for t in self.active.values())):
            return
        job = _take_job(self.root, self.original, old["take"], self.body, self.settings)
        if old.get("ready") == _chapter_hash(job, old["take"]):
            compact_cache([job], self.settings["sample_rate"])

    def accept(self, jobs, preview):
        ticket = self.pending
        if not ticket.get("ready") or ticket.get("base") != self.base:
            raise ValueError("No completed preview for this edition. Run --regen-chapter first.")
        self.job = _take_job(self.root, self.original, ticket["take"], self.body, self.settings)
        if (not valid_wav(self.job.target, self.settings["sample_rate"]) or not preview.is_file()
                or digest(preview) != digest(self.job.target)
                or _chapter_hash(self.job, ticket["take"]) != ticket["ready"]):
            raise ValueError("Preview or its checkpoints changed. Regenerate the chapter before accepting.")
        jobs[int(self.number) - 1] = self.job
        return {**self.active, self.number: ticket["take"]}

    @contextmanager
    def activate(self, updated):
        """Commit the selected cache pointer with the validated staged exports."""
        self.verify_book()
        if _read(self.receipt) != self.pending or _read(self.registry) != self.active:
            raise ValueError("Chapter selection changed before publication")
        try:
            _write(self.registry, updated)
            yield
        except BaseException:
            _write(self.registry, self.active)
            raise
