"""Read the full description of ONE job posting from its link (only when the user asks for it).

Polite by design: one page per click, robots.txt is respected, short timeout, nothing is stored.
Many job sites build the page with JavaScript or block bots: then it returns ("", reason) and the
user can still paste the description by hand.
"""
import html
import json
import re
from html.parser import HTMLParser
from urllib import robotparser
from urllib.parse import urlparse

import requests

USER_AGENT = "Skillscope/1.0 (student project; reads one job posting on user request)"
TIMEOUT = 12
MIN_CHARS = 400          # shorter than this = probably not the real description


def _allowed(url):
    """robots.txt check for this exact page (if robots.txt can't be read, we allow it)."""
    parts = urlparse(url)
    rp = robotparser.RobotFileParser()
    try:
        r = requests.get(f"{parts.scheme}://{parts.netloc}/robots.txt", timeout=6,
                         headers={"User-Agent": USER_AGENT})
        if r.status_code >= 400:
            return True
        rp.parse(r.text.splitlines())
        return rp.can_fetch(USER_AGENT, url)
    except requests.RequestException:
        return True


def _clean(text):
    text = html.unescape(re.sub(r"<(br|/p|/li|/h\d|/div)[^>]*>", "\n", str(text), flags=re.I))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def _from_json_ld(page):
    """Most job sites publish a schema.org JobPosting block for Google Jobs: the cleanest source."""
    for block in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', page, flags=re.S | re.I):
        try:
            data = json.loads(block.strip())
        except ValueError:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for item in items:
            if isinstance(item, dict) and "JobPosting" in str(item.get("@type", "")) and item.get("description"):
                return _clean(item["description"])
    return ""


class _TextBlocks(HTMLParser):
    """Collects visible text per block, skipping scripts, menus, headers and footers."""
    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "svg", "form", "button"}
    BLOCK = {"p", "li", "div", "section", "article", "h1", "h2", "h3", "h4", "br", "ul", "ol"}

    def __init__(self):
        super().__init__()
        self.skip, self.blocks, self.cur = 0, [], []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self._flush()

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in self.BLOCK:
            self._flush()

    def handle_data(self, data):
        if not self.skip and data.strip():
            self.cur.append(data.strip())

    def _flush(self):
        if self.cur:
            self.blocks.append(" ".join(self.cur))
            self.cur = []


def _from_html(page):
    """Fallback: the longest run of text blocks (the description is usually the biggest text on the page)."""
    parser = _TextBlocks()
    parser.feed(page)
    parser._flush()
    blocks = [b for b in parser.blocks if len(b) > 40]
    return "\n".join(blocks)[:8000]


def fetch_description(url):
    """Returns (description, source) or ("", reason why it failed)."""
    if not isinstance(url, str) or not url.startswith("http"):
        return "", "no link"
    if not _allowed(url):
        return "", "the site does not allow automatic reading (robots.txt)"
    try:
        r = requests.get(url, timeout=TIMEOUT, allow_redirects=True,
                         headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.8"})
    except requests.RequestException as e:
        return "", f"could not open the page ({type(e).__name__})"
    if r.status_code >= 400:
        return "", f"the site answered {r.status_code} (it probably blocks automatic reading)"
    final = urlparse(r.url).netloc
    if r.url != url and not _allowed(r.url):
        return "", f"{final} does not allow automatic reading (robots.txt)"
    text = _from_json_ld(r.text)
    source = f"{final} (structured job data)"
    if len(text) < MIN_CHARS:
        text, source = _from_html(r.text), f"{final} (page text)"
    if len(text) < MIN_CHARS:
        return "", f"{final} loads the description with JavaScript or hides it"
    return text[:8000], source
