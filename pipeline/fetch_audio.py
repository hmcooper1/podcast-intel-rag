import feedparser # for parsing RSS feeds
import requests
import os
import re
import json
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from .podcasts import PODCASTS

# Config -----------------------------------------------------
OUTPUT_DIR = "audio"
METADATA_DIR = "metadata"
DAYS_BACK = 7
# ------------------------------------------------------------

def sanitize_filename(title: str) -> str:
    """Remove special characters from episode title for use as filename"""
    return re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")

# built in python class for parsing html - use subclass to pull out text
class StripHTML(HTMLParser):
    """Pulls plain text out of an HTML string by ignoring all tags."""
    def __init__(self):
        super().__init__()
        self.text = []

    # htmlparser calls this method when it encounters text
    def handle_data(self, data):
        # add every piece of text to list
        self.text.append(data)

    def get_text(self):
        return " ".join(self.text).strip()

def strip_html(html: str) -> str:
    parser = StripHTML()
    parser.feed(html)
    return parser.get_text()

def fetch_feed(rss_url: str) -> feedparser.FeedParserDict:
    """Fetch and parse the RSS feed. Uses requests to fetch content first so that
    feeds like Substack's API endpoint parse correctly with feedparser."""
    print(f"  Fetching feed: {rss_url}")
    try:
        response = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        return feedparser.parse(response.content)
    except requests.exceptions.RequestException as e:
        print(f"  Failed to fetch feed: {e}")
        return feedparser.FeedParserDict(entries=[])

def is_recent(entry: feedparser.FeedParserDict, cutoff: datetime) -> bool:
    """Check if an episode was published after the cutoff date."""
    pub_date = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
    return pub_date >= cutoff

def parse_duration(raw: str) -> int:
    """Convert duration to seconds. Handles both 'HH:MM:SS' and raw seconds formats."""
    if not raw:
        return None
    if ":" in raw:
        # HH:MM:SS or MM:SS format
        parts = raw.strip().split(":")
        parts = [int(p) for p in parts]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        elif len(parts) == 2:
            return parts[0] * 60 + parts[1]
    return int(raw)  # raw seconds

def download_episode(entry: feedparser.FeedParserDict, podcast_id: str, output_dir: str) -> str:
    """
    1: Download a single episode mp3, returns path to saved file.
    2: Download metadata for episode: title, episode, publication date, duration.
    """
    # 1: grab audio url and create filepath: audio/{podcast_id}__{sanitized_title}.mp3
    if not entry.get("enclosures"):
        print(f"    Skipping (no audio): {entry.title}")
        return None
    audio_url = entry.enclosures[0].href
    filename = f"{podcast_id}__{sanitize_filename(entry.title)}.mp3"
    filepath = os.path.join(output_dir, filename)

    if os.path.exists(filepath):
        print(f"    Already exists, skipping: {filename}")
        return filepath

    print(f"    Downloading: {filename}")
    tmp_path = filepath + ".part"
    try:
        # stream=True to download in chunks
        response = requests.get(audio_url, stream=True, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        response.raise_for_status()

        # some hosts return an HTML error/redirect page with a 200 - don't save that as an mp3
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/" in content_type or "html" in content_type or "json" in content_type:
            print(f"    Skipping (not audio, got Content-Type '{content_type}'): {audio_url}")
            return None

        # save to a temp file in chunks to avoid loading entire file into memory,
        # then rename so a partial/failed download never looks like a finished mp3
        with open(tmp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        os.replace(tmp_path, filepath)
    except requests.exceptions.RequestException as e:
        print(f"    Download failed: {e}")
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return None

    print(f"    Saved: {filepath}")

    # 2: save metadata to a JSON file with the same name but .json extension
    pub_date = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc).date().isoformat()
    duration = parse_duration(entry.get("itunes_duration"))
    metadata = {
        "podcast_id": podcast_id,
        "episode_title": entry.title,
        "published_date": pub_date,
        "duration_seconds": duration,
        "description": strip_html(entry.get("summary", ""))
    }
    os.makedirs(METADATA_DIR, exist_ok=True)
    metadata_path = os.path.join(METADATA_DIR, filename.replace(".mp3", ".json"))
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)

    return filepath

def fetch_recent_episodes(podcast: dict, cutoff: datetime, output_dir: str):
    """Fetch and download all episodes from the last DAYS_BACK days for a podcast"""
    feed = fetch_feed(podcast["rss_feed"])
    downloaded = 0

    for entry in feed.entries:
        if not is_recent(entry, cutoff):
            # some feeds are not in order, so don't break, just skip old episodes
            continue

        download_episode(entry, podcast["id"], output_dir)
        downloaded += 1

    if downloaded == 0:
        print(f"    No new episodes in the last {DAYS_BACK} days")
    else:
        print(f"  Found {downloaded} episode(s) in the last {DAYS_BACK} days")

def main():
    """Main function to fetch feed and download episodes"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cutoff = datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)
    print(f"Fetching episodes since {cutoff.strftime('%Y-%m-%d')}\n")

    for podcast in PODCASTS:
        print(f"Podcast: {podcast['name']}")
        fetch_recent_episodes(podcast, cutoff, OUTPUT_DIR)
        print()

    print(f"Done! Episodes saved to '{OUTPUT_DIR}/'")

if __name__ == "__main__":
    main()