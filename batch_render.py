"""Folder queue. Each check or render runs in a fresh single-book process."""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

from import_check import ImportReport
from library_output import digest
from preflight import check_space, lock_paths
from render_output import validate_companions


class BatchBook:
    def __init__(self, source, planned):
        self.source = source
        self.planned = planned
        self.result = {"status": "ready"}

    def audit_result(self, report):
        self.result.update(review=report["summary"]["review"],
                           listening_warnings=len(report.get("listening_warnings", [])))

    def check(self, args, index, names, source_hash, render_key, export_key, stem, audit, cover):
        """Under the book lock, verify an existing publication before skipping it."""
        folder = index.parent
        identity = {"index": str(index.resolve()), "render_key": render_key, "export_key": export_key}
        if self.planned and any(self.planned[k] != v for k, v in identity.items()):
            raise ValueError("Input or settings changed after batch preflight. Run the batch again.")
        self.result.update(identity)
        if args.audit or args.audio_checks:
            self.result["audit"] = str(audit)
        readalong = folder / f"{stem}.readalong.epub" if args.readalong_epub else None
        if not index.exists() and not index.is_symlink():
            paths = [folder / name for name in names]
            paths.extend(folder / f"{name}.vtt" for name in names)
            if readalong:
                paths.append(readalong)
            if any(p.exists() or p.is_symlink() for p in paths):
                raise ValueError(f"Existing book files without a matching sync index in {folder}. Use another --out.")
            return False

        # Never silently overwrite a different edition or an incomplete export.
        try:
            if index.is_symlink():
                raise ValueError("unsafe sync index")
            data = json.loads(index.read_text(encoding="utf-8"))
            source = data["source"]
            if (source["sha256"] != source_hash or source["render_key"] != render_key
                    or source.get("export_key", export_key) != export_key
                    or {a["href"] for a in data["audio"]} != names
                    or len(data["audio"]) != len(names)):
                raise ValueError("source, settings or track layout differs")
            audio = []
            for item in data["audio"]:
                path = folder / item["href"]
                if (path.is_symlink() or not path.is_file() or item["webvtt_href"] != item["href"] + ".vtt"
                        or path.stat().st_size != item["size_bytes"] or digest(path) != item["sha256"]):
                    raise ValueError(f"audio or track metadata changed for {path.name}")
                audio.append(path)
            durations = [(c["end_ms"] - c["start_ms"]) / 1000 for c in data["chapters"]]
            if not durations or any(d <= 0 for d in durations):
                raise ValueError("invalid chapter timeline")
            validate_companions(index, audio, durations, readalong)
            if args.library:
                if not (folder / "metadata.opf").is_file() or (cover and not (folder / "cover.jpg").is_file()):
                    raise ValueError("library companions missing")
                if self.source.suffix.lower() == ".epub" and digest(folder / f"{stem}.epub") != source_hash:
                    raise ValueError("library EPUB changed")
            if args.audit or args.audio_checks:
                self.audit_result(json.loads(audit.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Cannot verify existing book at {index}: {exc}. Check it or use another --out.") from exc
        self.result["status"] = "skipped"
        print(f"Verified completed book, skipping: {index.name}", flush=True)
        return True


def worker():
    # The parent forwards the profile's already resolved CLI arguments unchanged.
    import audiobook
    source, result_file = map(Path, sys.argv[1:3])
    del sys.argv[1:3]
    planned = json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else None
    book = BatchBook(source, planned)
    with ExitStack() as stack:
        code = audiobook.run(stack, batch_job=book)
    result_file.write_text(json.dumps(book.result), encoding="utf-8")
    return code


def run_one(source, result_file, *, planning):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), str(source), str(result_file)]
    if planning:
        command.append("--preflight")
    code = subprocess.call([*command, *sys.argv[1:]])
    if code in (130, -2, -15):
        raise KeyboardInterrupt
    if code:
        failure = {"status": "failed", "stage": "preflight" if planning else "render", "exit_code": code}
        if result_file.exists():
            error = json.loads(result_file.read_text(encoding="utf-8")).get("error")
            if error:
                failure["error"] = error
        return failure
    return json.loads(result_file.read_text(encoding="utf-8"))


def inputs(args, parser):
    if args.input or args.chapter is not None or args.preview is not None or args.title or args.cover or any((
            args.regen_chapter is not None, args.accept_chapter is not None, args.chapter_pronunciations,
            args.cache_status, args.inspect, args.import_report, args.list_voices)):
        parser.error("use --batch DIRECTORY for whole books without single-book options. Use --preflight to check.")
    if args.sync_text is False:
        parser.error("--batch uses synchronized text to verify completed books. Use --sync-text.")
    if args.cooldown is not None and args.cooldown < 0:
        parser.error("--cooldown must be nonnegative")
    folder = args.batch.resolve()
    if not folder.is_dir():
        parser.error(f"batch folder not found: {folder}")
    transcripts = {p.resolve() for p in (args.qwen_reference_text, args.vox_reference_text,
                                         args.fish_reference_text) if p}
    if args.qwen_reference:
        transcripts.add(args.qwen_reference.with_suffix(".txt").resolve())
    if args.engine in ("fish", "vox") and args.voice:
        transcripts.add(Path(args.voice).with_suffix(".txt").resolve())
    books = [p for p in folder.iterdir() if p.suffix.lower() in (".epub", ".txt")
             and not p.name.startswith(".") and not p.name.lower().endswith(".readalong.epub")
             and not p.is_symlink() and p.is_file() and p not in transcripts]
    if not books:
        parser.error(f"no EPUB or TXT books in {folder}")
    return sorted(books, key=lambda p: (p.name.casefold(), p.name))


def estimate(rows, cooldown):
    pending = [row for row in rows if row["status"] == "ready"]
    if not pending:
        return
    print(f"Batch: {len(pending)} pending, {sum(row['words'] for row in pending):,} words")
    if all(row["minutes"] is not None for row in pending):
        minutes = sum(row["minutes"] for row in pending) + (len(pending) - 1) * cooldown / 60
        print(f"  Estimated remaining: ~{minutes/60:.2f} h (excludes setup and export)")
    # Allow for caches retained on audit warnings even with compaction enabled.
    check_space([(Path(path), size) for row in pending for path, size in row["space"]])


def summary(rows, report):
    print("\nBatch summary")
    for row in rows:
        detail = f" ({row['stage']}, exit {row['exit_code']})" if "exit_code" in row else ""
        if "review" in row:
            detail += f" • {row['review']} for review, {row['listening_warnings']} listening warnings"
        if "error" in row:
            detail += f" • {row['error']}"
        print(f"  {row['status']}: {row['file']}{detail}")
    if report:
        print(f"Batch report: {report}")


def run_batch(args, parser):
    try:
        books = inputs(args, parser)
        output = Path(args.out)
        with ExitStack() as stack:
            lock_paths(stack, [output / ".batch"], check_only=args.preflight)
            work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="audio-star-batch-")))
            return queue(args, books, work, output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def queue(args, books, work, output):
    rows = [{"file": p.name, "status": "waiting"} for p in books]
    report = None
    cooldown = args.cooldown or 0
    if not args.preflight:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        report = output / "reports" / f"batch-{stamp}.json"

    def save():
        if report:
            ImportReport.save(report, {"books": rows})

    current = None
    try:
        destinations = {}
        for i, (source, row) in enumerate(zip(books, rows), 1):
            current = row
            print(f"\nChecking [{i}/{len(books)}] {source.name}", flush=True)
            row.update(run_one(source, work / str(i), planning=True))
            if row["status"] == "failed":
                continue
            target = Path(row["index"])
            key = str(target.parent if args.library else target).casefold()
            if key in destinations:
                other = destinations[key]
                reason = f"Same output for {other['file']} and {source.name}. Separate these books."
                if args.library and args.library_layout != "author":
                    reason += " For different authors, try --library-layout author."
                for conflict in (other, row):
                    conflict.update(status="failed", error=reason)
                raise ValueError(reason)
            destinations[key] = row
        current = None
        estimate(rows, cooldown)
        failed = any(r["status"] == "failed" for r in rows)
        if args.preflight or (args.fail_fast and failed):
            return int(failed)
        save()
        attempted = 0
        failures = 0
        for i, (source, row) in enumerate(zip(books, rows), 1):
            if row["status"] != "ready":
                continue
            if attempted and cooldown:
                print(f"Cooling down for {cooldown} seconds...", flush=True)
                time.sleep(cooldown)
            current = row
            print(f"\nRendering [{i}/{len(books)}] {source.name}", flush=True)
            row["status"] = "rendering"
            save()
            row.update(run_one(source, work / str(i), planning=False))
            current = None
            attempted += 1
            save()
            if row["status"] == "failed":
                failures += 1
                if failures >= 3:
                    print("Stopping after three consecutive render failures.", file=sys.stderr)
                if args.fail_fast or failures >= 3:
                    break
            else:
                failures = 0
        return int(any(r["status"] == "failed" for r in rows))
    except KeyboardInterrupt:
        if current:
            current["status"] = "interrupted"
        print("\nBatch stopped. Repeat the same command to resume.", file=sys.stderr)
        return 130
    finally:
        save()
        summary(rows, report)


if __name__ == "__main__":
    sys.exit(worker())
