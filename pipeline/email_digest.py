import os
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from openai import OpenAI
from supabase import create_client
from .preferences import USER_PREFERENCES, SEARCH_QUERIES
from .podcasts import DAD_PODCASTS
from .fetch_audio import strip_html
import feedparser
import requests
# simple mail transfer protocol library for sending emails
import smtplib
# email structure libraries for formatting the email content
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

load_dotenv()

# Config -----------------------------------------------------
DAYS_BACK = 7
TOP_N_EPISODES = 2
CHUNKS_PER_QUERY = 10   # chunks to retrieve per search query
TOP_EPISODES_TO_LLM = 6 # top scoring episodes to send to LLM
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-6.1-terra"  # gpt-5 was shut down 2026-12-11
# ------------------------------------------------------------

# ------------------------------------------------------------
# 1: News synthesis
# ------------------------------------------------------------
# get news descriptions, parse out text, and ask LLM to summarize the week's news in 4 sentences
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

def get_news_descriptions() -> list[dict]:
    """
    Fetch episode title and description for all 'news' category episodes
    from the last DAYS_BACK days.
    Returns a list of dicts with 'episode_title', 'podcast_name', 'description'.
    """
    cutoff = (datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)).date().isoformat()

    # eq: filter for category = news, gte: greater than or equal
    result = supabase.table("episodes").select(
        "episode_title, podcast_name, description"
    ).eq("category", "news").gte("published_date", cutoff).execute()

    return result.data


def generate_weekly_summary(episodes: list[dict]) -> str:
    """
    Strip HTML from each description and ask the LLM to write
    a one-paragraph summary of what happened in AI this week.
    """
    # build one block of text per episode: title, podcast name, and clean description
    episodes_text = ""
    for ep in episodes:
        clean_desc = strip_html(ep.get("description") or "")
        episodes_text += f"### {ep['episode_title']} ({ep['podcast_name']})\n{clean_desc}\n\n"

    prompt = f"""You are summarizing AI news from the past week based on podcast episode descriptions.

Below are descriptions from several AI news podcasts this week. Write one concise paragraph
of exactly 4 sentences summarizing the biggest stories. Be specific - name actual models, companies,
and announcements rather than speaking in generalities. When a story appears across multiple shows,
explicitly make a small note of this (e.g. "mentioned across several podcasts") as those
are the stories with the most traction. Only report what is explicitly mentioned. Do not infer or fill
in gaps. Do not use filler phrases like "gained attention", "was a key topic", "drew scrutiny",
"sparked debate", or similar, just state the facts directly. Ignore any sponsor mentions, timestamps,
URLs, email addresses, social media handles, newsletter plugs, and Patreon/Discord links. Pay attention
to early careers, job market, hiring, healthcare, biotechnology, or pharma, but only mention them if they
are explicitly discussed — do not bring them up if they are not mentioned.

Episodes:
{episodes_text}"""

    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content

# ------------------------------------------------------------
# 2: Dad recommendation
# ------------------------------------------------------------
def get_dad_descriptions() -> list[dict]:
    """
    Fetch episode titles and descriptions from the last DAYS_BACK days
    directly from each DAD_PODCASTS RSS feed.
    Returns a list of dicts with 'episode_title', 'podcast_name', 'description'.
    """
    episodes = []
    cutoff = datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)

    for podcast in DAD_PODCASTS:
        feed = feedparser.parse(podcast["rss_feed"])
        for entry in feed.entries:
            # skip episodes older than the cutoff
            pub_date = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
            if pub_date < cutoff:
                continue
            episodes.append({
                "episode_title": entry.get("title", ""),
                "podcast_name": podcast["name"],
                # descriptions are often in 'summary' for these feeds
                "description": entry.get("summary", ""),
            })
            
    return episodes


def generate_dad_recommendation(episodes: list[dict]) -> str:
    """
    Look at descriptions from the dad podcast RSS feeds and write a short
    paragraph recommending the episode(s) where tech/AI intersects with
    politics, law, or society.
    """
    episodes_text = ""
    for ep in episodes:
        clean_desc = strip_html(ep.get("description") or "")
        episodes_text += f"### {ep['episode_title']} ({ep['podcast_name']})\n{clean_desc}\n\n"

    prompt = f"""You are helping find the most interesting podcast episode from the past week
for someone who is interested in where technology and AI intersect with politics, law, and society.
Below are episode descriptions from several podcasts. Pick exactly one episode that best covers
this intersection and write 2-3 sentences about it. Name the episode and podcast, explain
what the tech/politics angle is, and why it's worth listening to. Do not use first-person language
like "I recommend" — just describe the episode directly. If nothing this week has a strong
tech/politics angle, pick the most interesting political or policy story and briefly note its
relevance to tech.

Only report what is explicitly mentioned in the descriptions - do not infer or make anything up.
Ignore sponsor mentions, timestamps, URLs, social media handles, and newsletter plugs.

Episodes:
{episodes_text}"""

    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


# ------------------------------------------------------------
# 3: Pick top 3 episodes for my interests
# ------------------------------------------------------------
def get_embedding(text: str) -> list[float]:
    """Get embedding vector from OpenAI for a chunk of text."""
    response = openai_client.embeddings.create(
        input=text,
        model=EMBEDDING_MODEL
    )
    return response.data[0].embedding

def search_query(query: str, limit: int = 15) -> list[dict]:
    """
    Embed a single query string and find the most similar chunks in Supabase.
    Total chunks returned is determined by the 'limit' parameter.
    Only returns chunks from episodes published within the last DAYS_BACK days.
    Returns a list of chunk dicts with id, episode_title, podcast_name etc.
    """
    embedding = get_embedding(query)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)).date().isoformat()
    result = supabase.rpc("match_chunks", {
        "query_embedding": embedding,
        "match_count": limit,
        "cutoff_date": cutoff
    }).execute()
    return result.data
 
def search_all_queries(queries: list[str]) -> tuple[list[dict], dict]:
    """
    Run each search query and combine results into one deduplicated list.
    If the same chunk appears for multiple queries, keeps the highest weight.
    Returns:
      - all_chunks: deduplicated list of chunk dicts for scoring episodes
      - per_query_contexts: dict of query -> list of chunk texts, for RAGAS eval
    """
    # use dict keyed by chunk id to easily find and update duplicates
    chunks_by_id = {}
    # store raw chunk texts and similarity scores per query for RAGAS context precision scoring
    per_query_contexts = {}
    per_query_scores = {}

    # for each query, get matching chunks and add to dict, keeping highest weight if duplicate
    for query, weight in queries:
        chunks = search_query(query, CHUNKS_PER_QUERY)
        per_query_contexts[query] = [c["chunk_text"] for c in chunks]
        per_query_scores[query] = [c["similarity"] for c in chunks]
        for chunk in chunks:
            cid = chunk["id"]
            if cid not in chunks_by_id:
                # first time seeing this chunk — store it with its weight
                chunk["weight"] = weight
                chunks_by_id[cid] = chunk
            else:
                # chunk already seen from another query — keep the higher weight
                chunks_by_id[cid]["weight"] = max(chunks_by_id[cid]["weight"], weight)

    return list(chunks_by_id.values()), per_query_contexts, per_query_scores

def score_episodes(chunks: list[dict]) -> dict:
    """
    Count how many relevant chunks each episode contributed.
    Returns a dict sorted by score (highest first), each entry containing 
    the score, podcast name, and matched excerpts.
    """
    # dict of dicts: episode_title > {score, podcast_name, excerpts}
    episodes = {}
 
    # for each chunk, add to the episode's score and save an excerpt (up to 300 chars) for context
    for chunk in chunks:
        title = chunk["episode_title"]
        if title not in episodes:
            episodes[title] = {
                "score": 0,
                "podcast_name": chunk.get("podcast_name", ""),
                "excerpts": []
            }
        episodes[title]["score"] += chunk.get("weight", 1.0)
        episodes[title]["excerpts"].append(" ".join(chunk["chunk_text"].split()[:100]))
 
    # convert dict to (key, value) pairs, sort by score, and convert back to dict
    return dict(sorted(episodes.items(), key=lambda x: x[1]["score"], reverse=True))

def get_all_episodes() -> dict:
    """Fetch all distinct episodes from the past DAYS_BACK days from the episodes table."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=DAYS_BACK)).date().isoformat()
    result = supabase.table("episodes").select(
        "episode_title, podcast_name"
    ).gte("published_date", cutoff).execute()

    # episodes table has one row per episode so no deduplication needed
    return {row["episode_title"]: row["podcast_name"] for row in result.data}

def get_top_episode_recommendations(episodes: dict, preferences: str) -> str:
    """
    Take the top scoring episodes and ask GPT-4o to pick the best 3.
    Sends each episode's score and excerpts along with the my preferences
    so the LLM can make a personalised, specific recommendation.
    """
    # get the top N episodes to send to the LLM, based on score (number of matching chunks)
    top_episodes = dict(list(episodes.items())[:TOP_EPISODES_TO_LLM])
 
    episodes_text = "\n\n---\n\n".join([
        f"Podcast: {v['podcast_name']}\n"
        f"Episode: {k}\n"
        f"Relevance score: {v['score']} matching chunks\n"
        f"Excerpts:\n" +
        "\n".join([f"- {e}" for e in v["excerpts"][:3]])
        # k: podcast episode title, v: dict with podcast name, score, and excerpts
        for k, v in top_episodes.items()
    ])
 
    prompt = f"""You are a personalized podcast recommendation engine.
 
Here are the user's interests and preferences:
{preferences}
 
Below are the most relevant podcast episodes this week, ranked by how many
chunks matched the user's interests. Each episode shows its relevance score
and excerpts from the matching chunks.
 
Select the top {TOP_N_EPISODES} DISTINCT episodes most valuable for this user.
STRICT RULE: Only ONE episode per podcast allowed across all {TOP_N_EPISODES} recommendations. No exceptions.
STRICT RULE: Never include more than one episode from "The AI Daily Brief" — even if the episodes are highly relevant.
I want to get variety of recommendations from different podcasts, and will be able to browse all the episodes at the bottom of the email anyway.
DO NOT recommend the same episode more than once.
For each, explain SPECIFICALLY why it matches their interests — reference
both the episode content AND their stated preferences.
 
When selecting the top {TOP_N_EPISODES} episodes, prioritize in this order:
1. Early career and new graduate experiences and advice
2. Biotech, pharma, or health and AI intersection
3. Practical AI tools and workflows
4. AI agents and deployment (only if nothing better matches above)

Format each recommendation exactly like this example — no extra labels, no deviations (replace "Episode Title" with the actual episode title):
#1. Episode Title (The AI Daily Brief)
Why this is for you: ...
What you'll take away: ...

Write 2-3 sentences for "Why this is for you" and 3-4 sentences for "What you'll take away".
Name the specific tools, examples, numbers, and arguments that appear in the excerpts, and do not
invent any. Keep each field on a single line with no bullet points or line breaks.

Use the actual podcast name from the "Podcast:" field in each episode's data above.
 
Episodes:
{episodes_text}"""
 
    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# ------------------------------------------------------------
# 3: Build HTML email and send email functions
# ------------------------------------------------------------
def render_rec_block(block: dict) -> str:
    """
    Helper: turns one recommendation dict into an HTML card string for build_html_email.
    """
    return (
        # border left: purple stripe on the left
        f'<div style="background:#f9f9f9;border-left:4px solid #6c63ff;'
        # space inside the card and between cards, rounded corners on right
        f'padding:16px 20px;margin-bottom:16px;border-radius:0 8px 8px 0;">'
        # episode number + title
        f'<div style="font-size:16px;font-weight:700;color:#1a1a2e;margin-bottom:10px;">{block["title"]}</div>'
        # "why" line - span labels "what you'll take away" in purple, rest in dark grey
        f'<div style="font-size:14px;color:#444;margin-bottom:6px;">'
        f'<span style="font-weight:600;color:#6c63ff;">Why this is for you:</span> {block["why"]}</div>'
        # "takeaway" line
        f'<div style="font-size:14px;color:#444;">'
        f'<span style="font-weight:600;color:#6c63ff;">What you\'ll take away:</span> {block["takeaway"]}</div>'
        f'</div>'
    )

def build_html_email(week_of: str, recommendations: str, episode_list: str, weekly_summary: str = "", dad_recommendation: str = "", dad_episodes: list = None) -> str:
    """
    Convert the digest content into a pretty HTML email string.
    Takes the main pieces of content already built in
    generate_digest() and wraps them in HTML/CSS.
    """

    # --------------------------
    # A: parse the recommendations string into structured blocks
    # the LLM returns recommendations as plain text like:
    #   #1. Episode Title (Podcast Name)
    #   Why this is for you: ...
    #   What you'll take away: ...
    # split response into pieces so to style each part separately

    rec_blocks_html = ""
    # build each recommendation as a dict with title, why, and takeaway
    current = {"title": "", "why": "", "takeaway": ""}

    # split recommendations into lines (recieve plain text with newlines)
    for line in recommendations.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        
        # 1: new episode recommendation (starts with #1., #2., etc.)
        if line.startswith("#"):
            if current["title"]:
                # turn previous block into HTML and add to the full recommendations HTML
                rec_blocks_html += render_rec_block(current)
            # if no title is set (first episode), start a new block
            current = {"title": line, "why": "", "takeaway": ""}

        # 2: "why" line
        elif line.lower().startswith("why this is for you:"):
            current["why"] = line[len("why this is for you:"):].strip()

        # 3: "takeaway" line
        elif line.lower().startswith("what you'll take away:"):
            current["takeaway"] = line[len("what you'll take away:"):].strip()

    # add the last block to the HTML
    if current["title"]:
        rec_blocks_html += render_rec_block(current)

    # --------------------------
    # B: build the episode list rows as HTML
    # scored episodes are "1. Title (Podcast)", unscored are "- Title (Podcast)"

    ep_rows_html = ""
    for line in episode_list.strip().splitlines():
        line = line.strip()
        if not line:
            continue

        # scored episode (starts with #) - pull out the number and the rest of the line
        if line[0].isdigit():
            num, _, rest = line.partition(". ")
            # all combines to one HTML string with two columns: number and episode title
            ep_rows_html += (
                # tr: table row, td: table data - each ep is one row with two cells (number and title)
                f'<tr>'
                f'<td style="padding:8px 12px;color:#6c63ff;font-weight:700;width:28px;vertical-align:top;">{num}</td>'
                f'<td style="padding:8px 12px;color:#333;font-size:14px;">{rest}</td>'
                f'</tr>'
            )
        # unscored episode — shown dimmed and italic at the bottom
        else:
            rest = line.lstrip("- ")
            # all combines to one HTML string with two columns: dash and episode title
            ep_rows_html += (
                f'<tr>'
                f'<td style="padding:8px 12px;color:#ccc;width:28px;vertical-align:top;">—</td>'
                f'<td style="padding:8px 12px;color:#999;font-size:13px;font-style:italic;">{rest}</td>'
                f'</tr>'
            )

    # --------------------------
    # C: build dad episode rows (dimmed italic list, one row per episode)
    dad_rows_html = ""
    for ep in (dad_episodes or []):
        dad_rows_html += (
            f'<tr>'
            f'<td style="padding:6px 12px;color:#bbb;width:28px;vertical-align:top;">—</td>'
            f'<td style="padding:6px 12px;color:#aaa;font-size:13px;font-style:italic;">{ep["episode_title"]} ({ep["podcast_name"]})</td>'
            f'</tr>'
        )

    # --------------------------
    # D: create the full HTML document
    # use <table> tags instead of <div> tags to be safer for email clients

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <!-- tells mobile clients to render at device width, not zooming out -->
  <meta name="viewport" content="width=device-width,initial-scale=1">
</head>

<!-- fonts: tries helvetica neue first, then helvetica, then arial -->
<body style="margin:0;padding:0;background:#ffffff;font-family:'Helvetica Neue',Helvetica,Arial,sans-serif;">

  <!-- outer table just centers the 600px content column -->
  <table width="100%" cellpadding="0" cellspacing="0" style="background:#ffffff;">
    <tr><td align="center">

      <!-- main content column, 600px wide (standard email width) -->
      <table width="600" cellpadding="0" cellspacing="0">

        <!-- ── HEADER ── -->
        <tr>
          <td style="background:#6c63ff;padding:36px 40px;text-align:center;">
            <!-- small all caps label at the top: PODCAST INTEL -->
            <div style="font-size:13px;font-weight:600;color:rgba(255,255,255,0.75);letter-spacing:3px;text-transform:uppercase;margin-bottom:8px;">Podcast Intel</div>
            <!-- main title: font-weight: thinner than normal -->
            <div style="font-size:28px;font-weight:300;color:#ffffff;letter-spacing:1px;">Your Weekly Digest</div>
            <!-- date subtitle -->
            <div style="font-size:13px;color:rgba(255,255,255,0.7);margin-top:8px;letter-spacing:1px;">{week_of}</div>
          </td>
        </tr>

        <!-- ── TOP PICKS ── -->
        <tr>
          <td style="padding:32px 40px 8px;">
            <!-- section label: top 3 picks for me -->
            <div style="font-size:11px;font-weight:700;color:#6c63ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:20px;">Top {TOP_N_EPISODES} picks for me</div>
            <!-- recommendation cards injected here -->
            {rec_blocks_html}
          </td>
        </tr>

        <!-- ── WHAT HAPPENED IN AI THIS WEEK ── -->
        <tr>
          <td style="padding:8px 40px 24px;">
            <!-- grey card with purple top border to visually separate from rec cards and episode list -->
            <div style="background:#f5f5f7;border-radius:0 8px 8px 0;border-left:4px solid #6c63ff;padding:20px 24px;">
              <div style="font-size:11px;font-weight:700;color:#6c63ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px;">What happened in AI this week</div>
              <!-- summary paragraph from news podcast descriptions -->
              <p style="font-size:14px;color:#444;line-height:1.7;margin:0;">{weekly_summary}</p>
            </div>
          </td>
        </tr>

        <!-- ── DAD RECOMMENDATION ── -->
        <tr>
          <td style="padding:8px 40px 24px;">
            <div style="background:#f5f5f7;border-radius:0 8px 8px 0;border-left:4px solid #6c63ff;padding:20px 24px;">
              <div style="font-size:11px;font-weight:700;color:#6c63ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px;">Dad's pick this week</div>
              <p style="font-size:14px;color:#444;line-height:1.7;margin:0;">{dad_recommendation}</p>
            </div>
          </td>
        </tr>

        <!-- ── ALL EPISODES ── -->
        <tr>
          <td style="padding:8px 40px 36px;">
            <div style="font-size:11px;font-weight:700;color:#6c63ff;letter-spacing:2px;text-transform:uppercase;margin-bottom:16px;">All episodes this week</div>
            <table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;">
              <tbody>
                {ep_rows_html}
              </tbody>
            </table>
          </td>
        </tr>

        <!-- ── DAD'S EPISODES ── -->
        <tr>
          <td style="padding:0 40px 36px;">
            <div style="font-size:11px;font-weight:700;color:#aaa;letter-spacing:2px;text-transform:uppercase;margin-bottom:16px;">Dad's episodes this week</div>
            <table width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;">
              <tbody>
                {dad_rows_html}
              </tbody>
            </table>
          </td>
        </tr>

        <!-- ── FOOTER ── -->
        <tr>
          <td style="border-top:1px solid #eee;padding:20px 40px;text-align:center;">
            <div style="font-size:12px;color:#bbb;">Generated by Hannah Cooper &nbsp;|&nbsp; {week_of}</div>
          </td>
        </tr>

      </table>
    </td></tr>
  </table>

</body>
</html>"""


RECIPIENT_EMAIL = "hannahmcooper19@gmail.com"

def send_email(subject: str, plain_body: str, html_body: str):
    """Send the digest as an email to yourself via Gmail SMTP."""
    gmail_address = os.getenv("GMAIL_ADDRESS")
    app_password = os.getenv("GMAIL_APP_PASSWORD")

    # multipart/alternative means the email contains two versions of the same content
    # the email client picks whichever it can render (HTML if it can, plain text if not)
    msg = MIMEMultipart("alternative")
    msg["From"] = gmail_address
    msg["To"] = RECIPIENT_EMAIL
    msg["Subject"] = subject

    # plain text attached first bc email clients use the last attachment they support
    # HTML goes second and will be preferred if client can render it
    msg.attach(MIMEText(plain_body, "plain"))
    msg.attach(MIMEText(html_body, "html"))

    # connect to gmail's server with SSL (to encrypt) and send the email
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_address, app_password)
        server.sendmail(gmail_address, RECIPIENT_EMAIL, msg.as_string())

    print(f"Email sent to {RECIPIENT_EMAIL}!")

# ------------------------------------------------------------
# 4: Main function to run the whole pipeline and send the email
# ------------------------------------------------------------
def log_to_notion(recommendations: str):
    """
    Parse the top 3 picks from the recommendations string and log each to Notion.
    Each line starting with # is a new pick: "#1. Episode Title (Podcast Name)"
    """
    notion_token = os.getenv("NOTION_TOKEN")
    database_id = os.getenv("NOTION_DATABASE_ID")

    if not notion_token or not database_id:
        print("  Notion credentials not set, skipping.")
        return

    headers = {
        "Authorization": f"Bearer {notion_token}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }

    run_date = datetime.now().strftime("%Y-%m-%d")

    for line in recommendations.strip().splitlines():
        line = line.strip()
        # picks start with #1., #2., #3.
        if not line.startswith("#") or "." not in line:
            continue
        content = line.split(".", 1)[1].strip()
        # format is "Episode Title (Podcast Name)"
        if "(" not in content or not content.endswith(")"):
            continue
        title = content[:content.rfind("(")].strip()
        podcast = content[content.rfind("(") + 1:-1].strip()

        row = {
            "parent": {"database_id": database_id},
            "properties": {
                "Episode Name": {"title": [{"text": {"content": title}}]},
                "Channel": {"multi_select": [{"name": podcast}]},
                "Date": {"date": {"start": run_date}},
            },
        }
        response = requests.post("https://api.notion.com/v1/pages", headers=headers, json=row)
        if response.status_code == 200:
            print(f"  Logged to Notion: {title[:60]}")
        else:
            print(f"  Notion failed for '{title[:40]}': {response.status_code}")


def generate_digest():
    """
    Run the full recommendation pipeline and send as email.
 
    Workflow:
    1. Fetch news episode descriptions and generate weekly AI summary
    2. Fetch dad podcast descriptions and generate episode recommendation
    3. Run multi-query search to find relevant chunks
    4. Score episodes by chunk count (weighted by priority)
    5. Ask LLM to pick top 3 (send top 6) and explain why
    6. Build episode list (scored + unscored)
    7. Combine into digest string and email it
    """
    week_of = datetime.now().strftime("%B %d, %Y")

    # 1: fetch news episode descriptions and generate weekly summary
    print("Fetching news episode descriptions...")
    news_episodes = get_news_descriptions()
    print(f"  Found {len(news_episodes)} news episodes - generating summary...\n")
    weekly_summary = generate_weekly_summary(news_episodes)

    # 2: fetch dad podcast descriptions and generate recommendation
    print("Fetching dad podcast descriptions...")
    dad_episodes = get_dad_descriptions()
    print(f"  Found {len(dad_episodes)} dad podcast episodes - generating recommendation...\n")
    dad_rec = generate_dad_recommendation(dad_episodes)

    # 3: run all search queries and collect chunks
    print(f"Running {len(SEARCH_QUERIES)} preference searches...\n")
    all_chunks, per_query_contexts, per_query_scores = search_all_queries(SEARCH_QUERIES)
    print(f"Found {len(all_chunks)} unique relevant chunks\n")

    # 4: score episodes by how many chunks matched
    print("Scoring episodes...")
    scored_episodes = score_episodes(all_chunks)
    for title, data in list(scored_episodes.items())[:TOP_EPISODES_TO_LLM]:
        print(f"  {data['score']} chunks — {title[:60]}")
    print()

    # 5: ask LLM to pick top 3 from highest scoring episodes (6)
    print("Generating recommendations...")
    recommendations = get_top_episode_recommendations(scored_episodes, USER_PREFERENCES)

    # 6: save per-query contexts to supabase for ragas context precision scoring
    print("Saving eval data...")
    run_date = datetime.now(timezone.utc).date().isoformat()
    existing = supabase.table("eval_query_runs").select("id").eq("run_date", run_date).execute()
    if existing.data:
        print(f"  Eval data already saved for {run_date}, skipping.\n")
    else:
        for query, contexts in per_query_contexts.items():
            supabase.table("eval_query_runs").insert({
                "run_date": run_date,
                "query": query,
                "contexts": contexts,
                "similarity_scores": per_query_scores[query],
            }).execute()
        print(f"  Saved {len(per_query_contexts)} query runs for {run_date}\n")

    # 7: build full episode list - scored first (in order), then unscored at the bottom
    all_episodes = get_all_episodes()
    episode_list = ""
    for i, (title, data) in enumerate(scored_episodes.items(), start=1):
        episode_list += f"{i}. {title} ({data['podcast_name']})\n"
    # unscored episodes had no chunks match any query
    unscored = [t for t in all_episodes if t not in scored_episodes]
    for title in unscored:
        episode_list += f"- {title} ({all_episodes[title]})\n"

    # 8: build full digest string (backup in case HTML cannot render)
    digest = f"""
=====================================
PODCAST INTEL DIGEST: {week_of}
=====================================

TOP {TOP_N_EPISODES} EPISODES FOR YOU THIS WEEK
-------------------------------------
{recommendations}

WHAT HAPPENED IN AI THIS WEEK
-------------------------------------
{weekly_summary}

DAD'S PICK THIS WEEK
-------------------------------------
{dad_rec}

ALL EPISODES THIS WEEK (by relevance)
-------------------------------------
{episode_list}
=====================================
"""

    # build the pretty html version and send both (email client picks whichever it supports)
    html_digest = build_html_email(week_of, recommendations, episode_list, weekly_summary, dad_rec, dad_episodes)
    send_email(subject=f"Podcast Intel Digest for {week_of}", plain_body=digest, html_body=html_digest)

    print("Logging top picks to Notion...")
    try:
        log_to_notion(recommendations)
    except Exception as e:
        print(f"  Notion logging failed: {e}")

if __name__ == "__main__":
    generate_digest()