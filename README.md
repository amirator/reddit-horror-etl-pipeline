# YouTube Horror Story Generator

**One command → ready-to-upload HD horror video.**

Fetches top Reddit horror stories, generates synced cinematic visuals, creepy narration, subtitles, BGM, pro editing effects, thumbnail, and YouTube metadata.

## Quick Start

```powershell
cd C:\Users\amira\reddit-horror-pipeline
pip install -r requirements.txt
python run_daily.py
```

That's it. Your video lands in `output/YYYY-MM-DD/`:

| File | Purpose |
|------|---------|
| `horror_story_HD.mp4` | 1080p video, ready to upload |
| `thumbnail.jpg` | YouTube thumbnail |
| `youtube_metadata.json` | Title, description, tags, chapters |
| `UPLOAD_READY.json` | Quick summary of all paths |

## What It Does

1. **Story** — Top post from r/nosleep, r/shortscarystories, r/creepyencounters (past 24h, 500+ words, SFW)
2. **Scenes** — Splits into visual beats with AI image prompts (GPT-4o if keyed, else smart rules)
3. **Voice** — Deep horror narration via edge-tts (free) or ElevenLabs (premium)
4. **Images** — Pollinations AI backgrounds synced per scene (free) or DALL-E HD
5. **Audio** — Procedural creepy ambient BGM with sidechain ducking under narration
6. **Edit** — Ken Burns, vignette, film grain, word-synced subtitles, lighting pulses on scary words, intro card
7. **Package** — Thumbnail + full YouTube upload metadata with chapters

## Free vs Premium

| Feature | Free (default) | Premium (.env keys) |
|---------|----------------|---------------------|
| Reddit | Public JSON API | PRAW (optional) |
| Story split | Rule-based | GPT-4o |
| Narration | edge-tts | ElevenLabs |
| Images | Pollinations AI | DALL-E 3 HD |
| BGM | Procedural generator | Your own `assets/bgm/` library |

## Options

```powershell
python run_daily.py                          # full pipeline
python run_daily.py --subreddit nosleep      # force subreddit
python run_daily.py --dry-run                # fetch + process only
python run_daily.py --skip-images            # reuse existing images on re-run
```

## Custom BGM

Drop `.mp3` or `.wav` files into `assets/bgm/` — one is picked randomly each run.

## Daily Automation (Windows Task Scheduler)

1. Open Task Scheduler → Create Basic Task
2. Trigger: Daily at your preferred time
3. Action: Start a program
   - Program: `python`
   - Arguments: `run_daily.py`
   - Start in: `C:\Users\amira\reddit-horror-pipeline`

## Output Quality

- **Resolution:** 1920×1080 (16:9)
- **Codec:** H.264 CRF 18
- **FPS:** 30
- **Audio:** AAC 192kbps with sidechain-compressed BGM