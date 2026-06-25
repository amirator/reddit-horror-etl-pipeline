"""Fetch top horror stories from Reddit (PRAW or public JSON API)."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Literal

import requests

logger = logging.getLogger(__name__)

MIN_WORD_COUNT = 500
IDEAL_MAX_WORDS = 2800  # ~15-18 min narration — YouTube horror sweet spot
DEFAULT_SUBREDDITS = ("nosleep", "shortscarystories", "creepyencounters", "TheTruthIsHere")

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_REDDIT_EDIT_PATTERN = re.compile(r"(edit|update)\s*:\s*.+$", re.IGNORECASE | re.MULTILINE)
_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _pre_clean_text(raw: str) -> str:
    text = _URL_PATTERN.sub("", raw)
    text = _MARKDOWN_LINK_PATTERN.sub(r"\1", text)
    text = _REDDIT_EDIT_PATTERN.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _qualifies(
    post: dict[str, Any],
    min_words: int,
    max_words: int | None = IDEAL_MAX_WORDS,
) -> bool:
    if post.get("stickied"):
        return False
    if post.get("over_18"):
        return False
    if not post.get("selftext"):
        return False
    body = _pre_clean_text(post["selftext"])
    wc = _word_count(body)
    if wc < min_words:
        return False
    if max_words is not None and wc > max_words:
        return False
    return True


def _best_qualifying_post(
    posts: list[dict[str, Any]],
    subreddit_name: str,
    min_words: int,
) -> dict[str, Any] | None:
    """Prefer ideal-length posts; fall back to longest qualifying (will be trimmed)."""
    ideal: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []

    for post in posts:
        if post.get("stickied") or post.get("over_18") or not post.get("selftext"):
            continue
        body = _pre_clean_text(post["selftext"])
        wc = _word_count(body)
        if wc < min_words:
            continue
        mapped = {
            "id": post.get("id", ""),
            "title": post.get("title", ""),
            "selftext": post.get("selftext", ""),
            "author": post.get("author", "[deleted]"),
            "permalink": post.get("permalink", ""),
            "score": post.get("score", 0),
            "stickied": False,
            "over_18": False,
            "_wc": wc,
        }
        if wc <= IDEAL_MAX_WORDS:
            ideal.append(mapped)
        else:
            fallback.append(mapped)

    pool = ideal if ideal else fallback
    if not pool:
        return None

    pool.sort(key=lambda p: p.get("score", 0), reverse=True)
    chosen = pool[0]
    logger.info(
        "Selected r/%s post %s — %r (%d words, score=%d)",
        subreddit_name,
        chosen["id"],
        chosen["title"][:70],
        chosen["_wc"],
        chosen.get("score", 0),
    )
    chosen.pop("_wc", None)
    return _post_to_story(chosen, subreddit_name)


def _post_to_story(post: dict[str, Any], subreddit: str) -> dict[str, Any]:
    body = _pre_clean_text(post["selftext"])
    return {
        "reddit_id": post["id"],
        "subreddit": subreddit,
        "title": post["title"],
        "author": post.get("author", "[deleted]"),
        "url": f"https://reddit.com{post['permalink']}",
        "score": post.get("score", 0),
        "word_count": _word_count(body),
        "raw_text": body,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def _reddit_headers() -> dict[str, str]:
    ua = os.environ.get(
        "REDDIT_USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    )
    return {
        "User-Agent": ua,
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
    }


def _parse_reddit_listing(children: list[dict[str, Any]], subreddit_name: str, min_words: int) -> dict[str, Any] | None:
    posts = [child.get("data", child) for child in children]
    return _best_qualifying_post(posts, subreddit_name, min_words)


def fetch_via_public_api(
    subreddit_name: str,
    *,
    min_words: int = MIN_WORD_COUNT,
    time_filter: Literal["day", "week"] = "day",
) -> dict[str, Any]:
    """No API keys — tries multiple Reddit JSON endpoints."""
    headers = _reddit_headers()
    endpoints = [
        f"https://old.reddit.com/r/{subreddit_name}/top.json",
        f"https://www.reddit.com/r/{subreddit_name}/top.json",
    ]
    last_error: Exception | None = None

    for url in endpoints:
        try:
            resp = requests.get(
                url,
                params={"t": time_filter, "limit": 30, "raw_json": 1},
                headers=headers,
                timeout=30,
            )
            resp.raise_for_status()
            children = resp.json()["data"]["children"]
            found = _parse_reddit_listing(children, subreddit_name, min_words)
            if found:
                return found
        except Exception as exc:
            last_error = exc
            logger.debug("Reddit endpoint %s failed: %s", url, exc)

    raise RuntimeError(
        f"No qualifying post in r/{subreddit_name} (min {min_words} words)."
        + (f" Last error: {last_error}" if last_error else "")
    )


def fetch_via_pullpush(
    subreddit_name: str,
    *,
    min_words: int = MIN_WORD_COUNT,
) -> dict[str, Any]:
    """PullPush archive API — reliable fallback when Reddit blocks direct access."""
    import time as _time

    url = "https://api.pullpush.io/reddit/search/submission/"
    now = int(_time.time())

    # Progressive time windows — PullPush 'after' filter can be sparse for 24h
    windows = [
        now - 86400,       # 1 day
        now - 3 * 86400,   # 3 days
        now - 7 * 86400,   # 1 week
        None,              # no time filter — best recent by score
    ]

    for after_ts in windows:
        params: dict[str, Any] = {
            "subreddit": subreddit_name,
            "sort": "desc",
            "sort_type": "score",
            "size": 100,
        }
        if after_ts is not None:
            params["after"] = after_ts

        resp = requests.get(url, params=params, headers=_reddit_headers(), timeout=45)
        resp.raise_for_status()
        posts = resp.json().get("data", [])
        if not posts:
            continue

        found = _best_qualifying_post(posts, subreddit_name, min_words)
        if found:
            logger.info("PullPush source (after=%s)", after_ts)
            return found

    raise RuntimeError(f"No qualifying PullPush post in r/{subreddit_name}.")


def fetch_via_praw(
    subreddit_name: str,
    *,
    min_words: int = MIN_WORD_COUNT,
    time_filter: Literal["day", "week"] = "day",
) -> dict[str, Any]:
    import praw

    client_id = os.environ["REDDIT_CLIENT_ID"]
    client_secret = os.environ["REDDIT_CLIENT_SECRET"]
    user_agent = os.environ.get("REDDIT_USER_AGENT", "horror-pipeline/2.0")

    reddit = praw.Reddit(client_id=client_id, client_secret=client_secret, user_agent=user_agent)
    sub = reddit.subreddit(subreddit_name)

    for submission in sub.top(time_filter=time_filter, limit=30):
        post = {
            "id": submission.id,
            "title": submission.title,
            "selftext": submission.selftext,
            "author": str(submission.author) if submission.author else "[deleted]",
            "permalink": submission.permalink,
            "score": submission.score,
            "stickied": submission.stickied,
            "over_18": submission.over_18,
        }
        if _qualifies(post, min_words):
            return _post_to_story(post, subreddit_name)

    raise RuntimeError(f"No qualifying post in r/{subreddit_name}.")


def fetch_top_story(
    subreddit_name: str | None = None,
    *,
    min_words: int = MIN_WORD_COUNT,
    time_filter: Literal["day", "week"] = "day",
) -> dict[str, Any]:
    """
    Try multiple subreddits; prefer PRAW if creds exist, else public API.
    """
    subs = [subreddit_name] if subreddit_name else list(DEFAULT_SUBREDDITS)
    use_praw = bool(os.environ.get("REDDIT_CLIENT_ID") and os.environ.get("REDDIT_CLIENT_SECRET"))

    fetchers: list = []
    if use_praw:
        fetchers.append(("praw", lambda s: fetch_via_praw(s, min_words=min_words, time_filter=time_filter)))
    fetchers.append(("reddit_json", lambda s: fetch_via_public_api(s, min_words=min_words, time_filter=time_filter)))
    fetchers.append(("pullpush", lambda s: fetch_via_pullpush(s, min_words=min_words)))

    errors: list[str] = []
    for sub in subs:
        if not sub:
            continue
        for name, fetch_fn in fetchers:
            try:
                return fetch_fn(sub)
            except Exception as exc:
                errors.append(f"r/{sub}/{name}: {exc}")
                logger.warning("Failed r/%s via %s: %s", sub, name, exc)

    raise RuntimeError("Could not fetch story. " + "; ".join(errors))