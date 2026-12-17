# Voice cloning and excerpt selection

Qwen3-TTS Base uses a short recording and an exact transcript as a reference.
It builds a prompt once per synthesis run and reuses it across segments.
There is no training step. Choose the delivery once per narrator, then reuse
the same pair across books.

Use your own or explicitly consented recordings, or a [synthetic narrator](INSTALL.md#design-your-own-audiobook-narrator).
These commands assume the [Faster-Qwen launcher and audit setup](INSTALL.md#faster-qwen-on-the-gtx-1080-ti)
and cached models. Run them from the repository root.

## 1. Find the narrator's usual cadence

1. Sample several parts of the recording. For a long audiobook, try 8–12
   short windows across early, middle and late chapters. Skip credits,
   headings, music, noisy edits, other speakers and character voices.
2. Shortlist clean stretches of ordinary storytelling. Start with about
   15–25 seconds containing two or three complete sentences. Longer clips
   consume more of Faster-Qwen's context for each new segment.
3. Listen for the narrator's usual pitch, emphasis and breathing. Compare
   individual sentences and pauses across candidates. A rushed opening and
   a drawn-out ending can average out to a perfectly ordinary reading rate.
   Prefer a representative delivery over a fixed words-per-minute target.
4. Cut in the quiet gaps just outside the passage. Keep natural pauses
   inside it. Check the first and last syllables for clipping.

## 2. Prepare a private reference

Replace the example source, start time and duration with your selection.
Use a fresh name for each candidate. FFmpeg's `-n` protects existing clips.

```sh
mkdir -p voices/private
ffmpeg -n -ss 00:03:15.20 -i "recording.m4b" -t 20.4 \
  -map 0:a:0 -map_metadata -1 -ac 1 -ar 24000 -c:a pcm_s16le \
  voices/private/narrator-a.wav
```

Save the exact spoken words in `voices/private/narrator-a.txt` as UTF-8.
Check any automatic transcription against the clip, especially names,
numbers and contractions. Use punctuation that reflects the delivery.
Omit speaker labels, timestamps and stage directions. The launcher finds
the adjacent transcript automatically.

## 3. Compare two short previews

Use the same passages and settings for each candidate. Change `take` to a
fresh label for an independent rerun so cached audio cannot mask variation.

```sh
ref="voices/private/narrator-a.wav"
take="narrator-a-01"
for passage in samples/narration_prose.txt samples/model_eval_dialogue.txt
do
  ./render_book.sh "$passage" --qwen-reference "$ref" --speed 1.0 \
    --preview 120 --format wav --split --no-sync-text \
    --out "out/auditions/$take" --cache-dir ".cache/auditions/$take" || break
done
```

Listen in `out/auditions/narrator-a-01/previews/`. Check the prose for a
natural opening and breathing, then listen to the dialogue for believable
pauses, emotion and a stable narrator. The audit can flag missing or repeated
words. Judge delivery and pronunciation by ear.

If a take sounds rushed, compare a **different passage from the same recording**
with Qwen reading those exact words. Trim only outer silence for measurement.
Compare total duration and internal pauses separately. For identical words,
divide the original duration by the generated duration to get relative
speed. A 22-second original read in 20 seconds is 10% faster. Repeat if the
result is close. Try another reference before changing speed. Qwen's `--speed`
applies a pitch-preserving tempo change after synthesis and scales pauses too.
If the dialogue sounds natural and the prose is easy to follow, keep that
take even if the reading rates differ slightly.

## 4. Reuse the chosen voice

Create `profiles/private/` and copy your working Qwen profile (for example,
`profiles/gtx-1080-ti.toml`) to `profiles/private/narrator.toml`. Under
`[options]`, set `qwen_reference = "voices/private/narrator-a.wav"` and
`speed = 1.0` or your chosen value. Replace existing keys. Remove any stale
`qwen_reference_text` override and check that `AUDIOSTAR_NARRATOR` is unset
because it overrides the profile's reference.

```sh
./render_book.sh --profile narrator "book.epub" --preflight
./render_book.sh --profile narrator "book.epub"
```

Keep the WAV, transcript and settings unchanged when resuming. Store source
timestamps and listening notes privately alongside the pair. Keep the bundled
voice intact. Git ignores `voices/private/`, `profiles/private/`, `out/`
and `.cache/`. This protects against ordinary staging. Edits to tracked
templates and files added with `git add -f` can still be published.
After review, discard only the unwanted audition files and their matching
take caches. Preserve source recordings and active book checkpoints.

## CPU and GPU use

With staged Faster-Qwen, the CPU loads weights and encodes the reference audio.
The GPU computes the speaker embedding, generates speech tokens and later
decodes the waveform in a separate pass. A CPU temperature spike at startup
doesn't identify the bottleneck. Compare the timings for both rendering
passes and the separate audit before tuning performance.
