#!/usr/bin/env python3

"""
TV MIDTVEST fetcher.

Imports article text, images and video from a tvmidtvest.dk article (or
/video/klip/) URL and creates a project folder.

Strategy (see fetchers/README.md for the plugin contract):
- Extraction is driven by the page's JSON-LD (`NewsArticle` / `VideoObject`),
  which on tvmidtvest.dk carries clean headline, articleBody, author, ISO
  publish date, captioned images and the article's own video(s).
- The article's video(s) live in `NewsArticle.video[]` as VideoObject; the
  jwplayer media id is embedded in the poster `thumbnailUrl`. We resolve each
  media id via the jwplayer delivery API to the best MP4 rendition.
- The repeated "Teaser" carousel of front-page stories embedded on every
  article page is ignored, because we only follow videos referenced from
  JSON-LD rather than scanning the player markup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlparse
from urllib.request import Request, urlopen

REQUEST_TIMEOUT_SECONDS = 30
USER_AGENT = "videofy-minimal-fetch-tvmidtvest/1.0"
JW_MEDIA_API = "https://cdn.jwplayer.com/v2/media/{media_id}"

BRAND_ID = "tvmidtvest"


class TvmvImportError(Exception):
    """Raised when importing from a tvmidtvest.dk URL fails."""


@dataclass
class MediaResult:
    rel_path: str
    byline: str | None
    start_from: float | None = None
    end_at: float | None = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def to_utc_iso_z(value: str) -> str | None:
    """Normalize an ISO datetime to strict UTC form ending in 'Z'.

    tvmidtvest.dk emits offset datetimes like '2026-06-25T08:17:00+02:00', but
    the generation manifest schema requires a UTC 'Z' timestamp. Returns None
    if the value cannot be parsed as a datetime.
    """
    raw = value.strip()
    if not raw:
        return None
    candidate = f"{raw[:-1]}+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def sanitize_project_id(raw: str) -> str:
    candidate = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._")
    if not candidate:
        raise TvmvImportError("Could not derive a valid project id")
    if not candidate[0].isalnum():
        candidate = f"p-{candidate}"
    return candidate


def _slug_from_url(url: str) -> str:
    parsed = urlparse(url)
    segments = [segment for segment in parsed.path.split("/") if segment]
    if segments:
        joined = "-".join(segments[-2:])
        return sanitize_project_id(joined.lower())[:100]
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    return f"url-{digest}"


def derive_project_id(url: str, project_id: str | None) -> str:
    if project_id:
        return sanitize_project_id(project_id)
    return sanitize_project_id(f"tvmv-{_slug_from_url(url)}")


def _normalize_inline_text(raw: str) -> str:
    return re.sub(r"\s+", " ", unescape(raw)).strip()


def _normalize_text(raw: str) -> str:
    text = unescape(raw).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned: list[str] = []
    previous_blank = True
    for line in lines:
        if not line:
            if not previous_blank:
                cleaned.append("")
            previous_blank = True
            continue
        cleaned.append(line)
        previous_blank = False
    return "\n".join(cleaned).strip()


def _unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        clean = value.strip()
        if not clean or clean in seen:
            continue
        out.append(clean)
        seen.add(clean)
    return out


def _is_http_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def request_text(url: str, timeout: int) -> tuple[str, str]:
    req = Request(
        url=url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "da-DK,da;q=0.9,en;q=0.8",
        },
        method="GET",
    )
    try:
        with urlopen(req, timeout=timeout) as response:
            raw = response.read()
            final_url = response.geturl()
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                text = raw.decode(charset, errors="replace")
            except LookupError:
                text = raw.decode("utf-8", errors="replace")
            return text, final_url
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")[:600]
        raise TvmvImportError(f"HTTP {exc.code} from {url}: {details}") from exc
    except URLError as exc:
        raise TvmvImportError(f"Request failed for {url}: {exc.reason}") from exc


# --- JSON-LD extraction -----------------------------------------------------

_LDJSON_RE = re.compile(
    r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>',
    re.IGNORECASE | re.DOTALL,
)


def extract_ldjson_nodes(html: str) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for raw in _LDJSON_RE.findall(html):
        payload: Any
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            try:
                payload = json.loads(raw.replace("\n", " ").replace("\t", " ").strip())
            except json.JSONDecodeError:
                continue
        _collect_nodes(payload, nodes)
    return nodes


def _collect_nodes(value: Any, out: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        out.append(value)
        graph = value.get("@graph")
        if graph is not None:
            _collect_nodes(graph, out)
    elif isinstance(value, list):
        for item in value:
            _collect_nodes(item, out)


def _type_values(node: dict[str, Any]) -> list[str]:
    value = node.get("@type")
    if isinstance(value, list):
        return [str(v).lower() for v in value]
    if isinstance(value, str):
        return [value.lower()]
    return []


_ARTICLE_TYPES = {"newsarticle", "article", "reportagenewsarticle", "liveblogposting"}


def choose_article_node(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_score = -1
    for node in nodes:
        if not (_ARTICLE_TYPES & set(_type_values(node))):
            continue
        score = 0
        score += 8 if isinstance(node.get("articleBody"), str) else 0
        score += 6 if node.get("headline") else 0
        score += 4 if node.get("author") else 0
        score += 3 if node.get("datePublished") else 0
        score += 2 if node.get("video") else 0
        if score > best_score:
            best, best_score = node, score
    return best


def choose_video_node(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
    for node in nodes:
        if "videoobject" in _type_values(node):
            return node
    return None


# --- Field pickers ----------------------------------------------------------


def _parse_author_names(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        clean = _normalize_inline_text(value)
        if clean:
            out.append(clean)
    elif isinstance(value, dict):
        out.extend(_parse_author_names(value.get("name")))
    elif isinstance(value, list):
        for item in value:
            out.extend(_parse_author_names(item))
    return out


def join_byline(names: list[str]) -> str:
    deduped = _unique_keep_order(names)
    if not deduped:
        return ""
    if len(deduped) == 1:
        return f"Af {deduped[0]}"
    return f"Af {', '.join(deduped[:-1])} og {deduped[-1]}"


def pick_title(article: dict[str, Any] | None, meta_og: dict[str, str], page_title: str) -> str:
    if article:
        headline = article.get("headline")
        if isinstance(headline, str) and headline.strip():
            return _normalize_inline_text(headline)
    if meta_og.get("og:title"):
        return _normalize_inline_text(meta_og["og:title"])
    if page_title:
        return _normalize_inline_text(page_title.split("|")[0])
    return "Untitled tvmidtvest article"


def pick_byline(article: dict[str, Any] | None) -> str:
    if not article:
        return ""
    return join_byline(_parse_author_names(article.get("author")))


def pick_pubdate(article: dict[str, Any] | None, video: dict[str, Any] | None) -> str:
    for node in (article, video):
        if not node:
            continue
        for key in ("datePublished", "uploadDate", "dateCreated", "dateModified"):
            value = node.get(key)
            if isinstance(value, str) and value.strip():
                normalized = to_utc_iso_z(value)
                if normalized:
                    return normalized
    return utc_now_iso()


def pick_text(title: str, article: dict[str, Any] | None, meta_og: dict[str, str]) -> str:
    if article:
        body = article.get("articleBody")
        if isinstance(body, str) and len(body.strip()) > 60:
            return _normalize_text(body)
    description = meta_og.get("og:description") or meta_og.get("description")
    if description:
        clean = _normalize_inline_text(description)
        if clean:
            return f"{title}\n\n{clean}"
    return title


@dataclass
class ImageCandidate:
    url: str
    caption: str | None


def _collect_images(value: Any, out: list[ImageCandidate]) -> None:
    if isinstance(value, str):
        if _is_http_url(value):
            out.append(ImageCandidate(url=value, caption=None))
    elif isinstance(value, dict):
        url = value.get("url") or value.get("contentUrl") or value.get("thumbnailUrl")
        if isinstance(url, str) and _is_http_url(url):
            caption = value.get("caption") or value.get("description")
            out.append(
                ImageCandidate(
                    url=url,
                    caption=_normalize_inline_text(caption) if isinstance(caption, str) else None,
                )
            )
    elif isinstance(value, list):
        for item in value:
            _collect_images(item, out)


def pick_images(article: dict[str, Any] | None, meta_og: dict[str, str]) -> list[ImageCandidate]:
    out: list[ImageCandidate] = []
    if article:
        _collect_images(article.get("image"), out)
        _collect_images(article.get("thumbnailUrl"), out)
    if meta_og.get("og:image"):
        out.append(ImageCandidate(url=meta_og["og:image"], caption=None))

    deduped: list[ImageCandidate] = []
    seen: set[str] = set()
    for item in out:
        key = item.url.split("?")[0]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


# --- Video resolution -------------------------------------------------------

_JW_MEDIA_ID_RE = re.compile(r"jwplayer\.com/v2/media/([A-Za-z0-9]+)")
_JW_VIDEO_FILE_RE = re.compile(r"jwplatform\.com/videos/([A-Za-z0-9]+)")


@dataclass
class VideoCandidate:
    media_id: str
    caption: str | None


def _media_id_from_url(value: str) -> str | None:
    match = _JW_MEDIA_ID_RE.search(value) or _JW_VIDEO_FILE_RE.search(value)
    return match.group(1) if match else None


def _collect_video_candidates(value: Any, out: list[VideoCandidate]) -> None:
    if isinstance(value, dict):
        caption = value.get("name") or value.get("description")
        caption = _normalize_inline_text(caption) if isinstance(caption, str) else None
        for key in ("thumbnailUrl", "contentUrl", "embedUrl", "url"):
            raw = value.get(key)
            if isinstance(raw, str):
                media_id = _media_id_from_url(raw)
                if media_id:
                    out.append(VideoCandidate(media_id=media_id, caption=caption))
                    break
    elif isinstance(value, list):
        for item in value:
            _collect_video_candidates(item, out)


def pick_video_candidates(
    article: dict[str, Any] | None,
    video_node: dict[str, Any] | None,
) -> list[VideoCandidate]:
    out: list[VideoCandidate] = []
    if article:
        _collect_video_candidates(article.get("video"), out)
    if video_node:
        _collect_video_candidates(video_node, out)

    deduped: list[VideoCandidate] = []
    seen: set[str] = set()
    for item in out:
        if item.media_id in seen:
            continue
        seen.add(item.media_id)
        deduped.append(item)
    return deduped


def resolve_jwplayer_mp4(media_id: str, timeout: int) -> str | None:
    """Resolve a jwplayer media id to the highest-resolution MP4 URL."""
    url = JW_MEDIA_API.format(media_id=media_id)
    try:
        payload_text, _ = request_text(url, timeout=timeout)
        payload = json.loads(payload_text)
    except (TvmvImportError, json.JSONDecodeError) as exc:
        print(f"[warn] could not resolve jwplayer media {media_id}: {exc}", file=sys.stderr)
        return None

    playlist = payload.get("playlist") or []
    if not playlist:
        return None
    sources = playlist[0].get("sources") or []

    best_url: str | None = None
    best_width = -1
    for source in sources:
        if source.get("type") != "video/mp4":
            continue
        file_url = source.get("file")
        if not isinstance(file_url, str):
            continue
        width = source.get("width") or 0
        try:
            width = int(width)
        except (TypeError, ValueError):
            width = 0
        if width >= best_width:
            best_width = width
            best_url = file_url
    return best_url


# --- Download + layout ------------------------------------------------------


def _ext_from_content_type(content_type: str | None, kind: str) -> str:
    if not content_type:
        return ".mp4" if kind == "video" else ".jpg"
    lookup = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
        "video/webm": ".webm",
    }
    return lookup.get(content_type.split(";")[0].strip().lower(), ".mp4" if kind == "video" else ".jpg")


def _filename_for_url(url: str, kind: str, index: int, content_type: str | None = None) -> str:
    basename = Path(unquote(urlparse(url).path)).name
    ext = ""
    if basename and "." in basename:
        suffix = Path(basename).suffix.lower()
        if re.fullmatch(r"\.[a-z0-9]{1,6}", suffix):
            ext = suffix
    if not ext:
        ext = _ext_from_content_type(content_type, kind)
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return f"{kind}-{index:03}-{digest}{ext}"


def download_media(url: str, target_file: Path, timeout: int, referer: str) -> str | None:
    target_file.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url=url, headers={"User-Agent": USER_AGENT, "Referer": referer}, method="GET")
    try:
        with urlopen(req, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type")
            with tempfile.NamedTemporaryFile(delete=False, dir=target_file.parent) as tmp:
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    tmp.write(chunk)
                tmp_path = Path(tmp.name)
        tmp_path.replace(target_file)
        return content_type
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="replace")[:400]
        raise TvmvImportError(f"Download failed ({exc.code}) for {url}: {details}") from exc
    except URLError as exc:
        raise TvmvImportError(f"Download failed for {url}: {exc.reason}") from exc


def build_generation_manifest(project_id: str) -> dict[str, Any]:
    now = utc_now_iso()
    return {
        "projectId": project_id,
        "brandId": BRAND_ID,
        "promptPack": BRAND_ID,
        "voicePack": BRAND_ID,
        "options": {
            "orientationDefault": "vertical",
            "segmentPauseSeconds": 0.4,
        },
        "createdAt": now,
        "updatedAt": now,
    }


def create_project_layout(project_dir: Path, force: bool) -> None:
    if project_dir.exists() and any(project_dir.iterdir()):
        if not force:
            raise TvmvImportError(
                f"Project directory already exists and is non-empty: {project_dir}. "
                "Use --force to replace it."
            )
        shutil.rmtree(project_dir)
    for rel in ("input/images", "input/videos", "working/uploads", "working/audio", "output"):
        (project_dir / rel).mkdir(parents=True, exist_ok=True)


# --- Meta tags (light, for fallbacks) ---------------------------------------

_META_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_ATTR_RE = re.compile(r'([a-zA-Z:-]+)\s*=\s*"([^"]*)"')
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def extract_meta(html: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    for tag in _META_RE.findall(html):
        attrs = {k.lower(): v for k, v in _ATTR_RE.findall(tag)}
        key = (attrs.get("property") or attrs.get("name") or "").strip().lower()
        content = attrs.get("content", "").strip()
        if key and content and key not in meta:
            meta[key] = content
    title_match = _TITLE_RE.search(html)
    page_title = _normalize_inline_text(title_match.group(1)) if title_match else ""
    return meta, page_title


# --- Orchestration ----------------------------------------------------------


def import_tvmv_article(
    url: str,
    project_id: str | None,
    projects_root: Path,
    timeout: int,
    force: bool,
    max_images: int,
    max_videos: int,
) -> Path:
    canonical_project_id = derive_project_id(url, project_id)
    project_dir = (projects_root / canonical_project_id).resolve()
    if not str(project_dir).startswith(str(projects_root.resolve())):
        raise TvmvImportError(f"Unsafe project path resolved: {project_dir}")

    html, final_url = request_text(url=url, timeout=timeout)
    meta_og, page_title = extract_meta(html)
    nodes = extract_ldjson_nodes(html)
    article_node = choose_article_node(nodes)
    video_node = choose_video_node(nodes)

    if not article_node and not video_node:
        raise TvmvImportError(
            f"No JSON-LD NewsArticle/VideoObject found at {final_url}. "
            "Is this a tvmidtvest.dk article or video page?"
        )

    title = pick_title(article_node, meta_og, page_title)
    byline = pick_byline(article_node)
    pubdate = pick_pubdate(article_node, video_node)
    text = pick_text(title, article_node, meta_og)

    image_candidates = pick_images(article_node, meta_og)[:max_images]
    video_candidates = pick_video_candidates(article_node, video_node)[:max_videos]

    create_project_layout(project_dir, force=force)

    image_results: list[MediaResult] = []
    for index, candidate in enumerate(image_candidates, start=1):
        provisional_name = _filename_for_url(candidate.url, kind="image", index=index)
        provisional_path = project_dir / "input" / "images" / provisional_name
        try:
            content_type = download_media(candidate.url, provisional_path, timeout=timeout, referer=final_url)
        except TvmvImportError as exc:
            print(f"[warn] could not download image: {candidate.url} ({exc})", file=sys.stderr)
            continue
        final_name = _filename_for_url(candidate.url, kind="image", index=index, content_type=content_type)
        final_path = provisional_path
        if final_name != provisional_name:
            final_path = project_dir / "input" / "images" / final_name
            provisional_path.replace(final_path)
        image_results.append(MediaResult(rel_path=f"images/{final_path.name}", byline=candidate.caption))

    video_results: list[MediaResult] = []
    resolved_video_urls: list[str] = []
    for index, candidate in enumerate(video_candidates, start=1):
        mp4_url = resolve_jwplayer_mp4(candidate.media_id, timeout=timeout)
        if not mp4_url:
            continue
        resolved_video_urls.append(mp4_url)
        provisional_name = _filename_for_url(mp4_url, kind="video", index=index)
        provisional_path = project_dir / "input" / "videos" / provisional_name
        try:
            content_type = download_media(mp4_url, provisional_path, timeout=timeout, referer=final_url)
        except TvmvImportError as exc:
            print(f"[warn] could not download video: {mp4_url} ({exc})", file=sys.stderr)
            continue
        final_name = _filename_for_url(mp4_url, kind="video", index=index, content_type=content_type)
        final_path = provisional_path
        if final_name != provisional_name:
            final_path = project_dir / "input" / "videos" / final_name
            provisional_path.replace(final_path)
        video_results.append(MediaResult(rel_path=f"videos/{final_path.name}", byline=candidate.caption))

    article_payload: dict[str, Any] = {
        "title": title,
        "byline": byline,
        "pubdate": pubdate,
        "text": text,
        "images": [{"path": item.rel_path, "byline": item.byline} for item in image_results],
        "videos": [
            {
                "path": item.rel_path,
                "byline": item.byline,
                "start_from": item.start_from,
                "end_at": item.end_at,
            }
            for item in video_results
        ],
    }

    source_payload: dict[str, Any] = {
        "requestedUrl": url,
        "finalUrl": final_url,
        "ldjsonNodeCount": len(nodes),
        "hasArticleNode": article_node is not None,
        "hasVideoNode": video_node is not None,
        "metaOg": meta_og,
        "selectedImageUrls": [c.url for c in image_candidates],
        "selectedVideoMediaIds": [c.media_id for c in video_candidates],
        "resolvedVideoUrls": resolved_video_urls,
    }

    (project_dir / "generation.json").write_text(
        json.dumps(build_generation_manifest(canonical_project_id), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (project_dir / "input" / "article.json").write_text(
        json.dumps(article_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (project_dir / "working" / "tvmv_source.json").write_text(
        json.dumps(source_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Created project: {canonical_project_id}")
    print(f"Path: {project_dir}")
    print(f"Images downloaded: {len(image_results)}")
    print(f"Videos downloaded: {len(video_results)}")
    return project_dir


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch article text/images/video from a tvmidtvest.dk URL and create a project folder.",
    )
    parser.add_argument("url", help="tvmidtvest.dk article or /video/klip/ URL")
    parser.add_argument("--project-id", dest="project_id", default=None, help="Optional project id")
    parser.add_argument(
        "--projects-root",
        dest="projects_root",
        default="projects",
        help="Projects root directory (default: projects)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=REQUEST_TIMEOUT_SECONDS,
        help=f"Request timeout in seconds (default: {REQUEST_TIMEOUT_SECONDS})",
    )
    parser.add_argument("--max-images", type=int, default=12, help="Maximum images to download (default: 12)")
    parser.add_argument("--max-videos", type=int, default=4, help="Maximum videos to download (default: 4)")
    parser.add_argument("--force", action="store_true", help="Replace project directory if it exists")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        import_tvmv_article(
            url=args.url,
            project_id=args.project_id,
            projects_root=Path(args.projects_root),
            timeout=args.timeout,
            force=args.force,
            max_images=max(args.max_images, 0),
            max_videos=max(args.max_videos, 0),
        )
    except TvmvImportError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
