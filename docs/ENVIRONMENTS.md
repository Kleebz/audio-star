# Keep a render on its original runtime

The launcher, new named jobs and desktop app share this checkout's
production selection. Without a promotion they use Faster-Qwen. The desktop app
saves a profile snapshot automatically when you accept a job. For the same
protection from a terminal, give the job a name. Run from the checkout.

~~~sh
./render_book.sh --job winter --batch "Books" --preflight
./render_book.sh --job winter
python3 environments.py --status
~~~

The first command records the job, checks its inputs and stops. The second
starts or resumes the saved command. Keep the folder contents and filenames
stable. A named CLI batch rediscovers the files in that directory on each
run. The desktop queue has its own reviewed list and private input copies.

For a single book use the same job for listening and repair. Keep the
checkpoints and listen before accepting a replacement.

~~~sh
./render_book.sh --job story "book.epub" --keep-cache
./render_book.sh --job story --cache-status
./render_book.sh --job story --regen-chapter 3
./render_book.sh --job story --accept-chapter 3
~~~

Choose a short name of letters, numbers, underscores or dashes. Put narration
and audit options in a [profile](HARDWARE.md). Choose the profile, destination,
bitrate, layout, retention and batch options when creating the job. Later
runs can omit all saved arguments. Preflight, cache status and chapter repair
are one-time actions. Use a new name for a new edition. For earlier jobs
without a snapshot repeat the [original command](USAGE.md#output-and-resume),
including legacy decoder and text options. Never migrate a cache by renaming it.

## Candidate and rollback

Keep the existing interpreter, assets, model snapshots and verifier installed.
Use a separate virtual environment and private profile for a candidate. Test
with the [sample procedure](VALIDATION.md) before considering a change. For a
separate edition use a different output **and** cache directory.

~~~sh
./render_book.sh --job audition --profile candidate "samples/demo.txt" \
  --out "out/candidate" --cache-dir ".cache/candidate" --preflight
~~~

Only after listening approval, use the following commands individually.
For example, replace `candidate` with `audio-cpp` to select offline Vulkan.
Promotion affects **ordinary launcher commands**, **new named jobs** and the
desktop **Production** choice. Bare `--doctor` and `--validate` target the
promoted profile. Explicit profiles and saved jobs keep their own settings.

An unnamed command has no saved job pin. After changing production, resume
older Faster-Qwen books with `./render_book.sh --fast "book.epub"` and their
original options. Use `--no-fast` for standard Qwen. Staged Qwen decoder,
precision, model size, text mode and CPU cache migration flags also select
the original launch path. Keep the original cache and output directories.

~~~sh
python3 environments.py --promote candidate
python3 environments.py --status
python3 environments.py --rollback
~~~

Rollback exchanges production and previous. The first promotion saves the
workstation profile if it is installed and identifiable. No command installs,
updates or retires packages. Retain environments referenced by job files and
the desktop queue even after a rollback. An unset previous slot has nothing
to restore.

## Recovery and privacy

- Local selection and job files live in `.cache/audio-star-environments/`.
  They record the working directory, interpreter, relevant package versions,
  resolved profile flags, compatibility level, local Qwen revision, verifier
  and hashes of the selected reference files. Changing a profile file later
  leaves its saved snapshot intact.
- The `audio-cpp` profile pins the local server build, adjacent GGML
  libraries, exact GGUF checksum, narrator and transcript. Its waveform
  checkpoints are separate from staged Qwen speech tokens. Preserve the
  portable installation and model snapshot for the life of the job.
- The render cache contains `runtime.json`. A full library export also saves
  a private runtime report in `out/reports/`. Synthesis and audit/export
  details are separate. Audit language or bitrate changes can reuse the same
  narration. A completed batch edition with different export settings still
  requires another output directory. Keep reports, logs and job files local.
- A mismatch stops generation. Restore the recorded interpreter, package
  versions, narrator files and local model cache reference, or use an
  isolated new edition. Snapshots describe the installed files. They cannot
  recover removed weights, identify unrecorded historical package versions,
  or recreate discarded chapter audio. Model revision tracking is specific
  to locally identifiable hub models. This does not freeze drivers or system
  libraries.
- The desktop app saves local receipts under its state directory after
  delivery. Those receipts support identification and verification. Use a
  retained CLI cache for chapter repair after temporary desktop work is gone.
