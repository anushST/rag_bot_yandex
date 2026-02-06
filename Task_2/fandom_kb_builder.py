#!/usr/bin/env python3
import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from bs4 import BeautifulSoup, Tag

DEFAULT_PAGES: List[str] = [
    # Characters
    'Anakin_Skywalker',
    'Darth_Vader',
    'Luke_Skywalker',
    'Leia_Organa',
    'Han_Solo',
    'Obi-Wan_Kenobi',
    'Yoda',
    'Chewbacca',
    'R2-D2',
    'C-3PO',
    'Ahsoka_Tano',
    'Padm%C3%A9_Amidala',
    'Qui-Gon_Jinn',
    'Sheev_Palpatine',
    'Darth_Sidious',
    'Count_Dooku',
    'Boba_Fett',
    # Factions / concepts
    'Jedi_Order',
    'Sith',
    'Galactic_Republic',
    'Galactic_Empire',
    'Rebel_Alliance',
    'The_Force',
    'Clone_Wars',
    'Order_66',
    # Places
    'Tatooine',
    'Coruscant',
    'Naboo',
    'Mustafar',
    'Dagobah',
    'Hoth',
    'Endor',
    'Alderaan',
    'Kamino',
    # Tech / objects
    'Lightsaber',
    'Hyperdrive',
    'Death_Star',
    'Millennium_Falcon',
]


def slugify(value: str) -> str:
    v = value.strip().lower()
    v = re.sub(r'[^a-z0-9]+', '-', v)
    v = re.sub(r'-{2,}', '-', v).strip('-')
    return v or 'doc'


def load_json(path: Path) -> Dict[str, str]:
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError('terms_map.json must be a JSON object: { "src": "dst", ... }')
    return {str(k): str(v) for k, v in data.items()}


def fetch_fandom_parse_html(api_base: str, page: str, timeout_s: int = 30) -> Tuple[str, str]:
    """
    Uses MediaWiki 'action=parse' to fetch rendered HTML of the article content.
    This avoids scraping full page chrome and reduces noise.
    """
    params = {
        'action': 'parse',
        'page': page,
        'prop': 'text',
        'format': 'json',
        'formatversion': '2',
        'redirects': '1',
    }
    headers = {
        'User-Agent': 'kb-builder/1.0 (RAG coursework; contact: local)',
        'Accept': 'application/json',
    }
    r = requests.get(api_base, params=params, headers=headers, timeout=timeout_s)
    r.raise_for_status()
    payload = r.json()
    if 'error' in payload:
        raise RuntimeError(f"API error for page='{page}': {payload['error']}")
    parsed = payload.get('parse') or {}
    title = parsed.get('title') or page
    html = (parsed.get('text') or '')
    if not html:
        raise RuntimeError(f'Empty HTML for page={page}')
    return title, html


def strip_noise(root: Tag) -> None:
    # Remove typical non-article blocks
    for selector in [
        'aside',
        'figure',
        'table',
        'sup.reference',
        'span.mw-editsection',
        'div.toc',
        'div.navbox',
        'div.reflist',
        'ol.references',
        'div.thumb',
        'div.gallery',
        'script',
        'style',
    ]:
        for el in root.select(selector):
            el.decompose()

    # Remove empty paragraphs
    for p in root.find_all('p'):
        if not p.get_text(strip=True):
            p.decompose()


def normalize_text(s: str) -> str:
    s = s.replace('\u00a0', ' ')
    s = re.sub(r'\s+\n', '\n', s)
    s = re.sub(r'\n{3,}', '\n\n', s)
    return s.strip()


def html_to_markdown(title: str, html: str) -> str:
    soup = BeautifulSoup(html, 'html.parser')
    root = soup

    strip_noise(root)

    parts: List[str] = [f'# {title}', '']

    allowed = {'h2', 'h3', 'h4', 'p', 'ul', 'ol', 'blockquote', 'pre'}
    for node in root.descendants:
        if not isinstance(node, Tag):
            continue
        if node.name not in allowed:
            continue

        text = node.get_text(' ', strip=True)
        if not text:
            continue

        # Kill citation artifacts like [ 31 ] / [1]
        text = re.sub(r'\[\s*\d+\s*\]', '', text)
        text = re.sub(r'\[\s*\d+\s*(?:,\s*\d+)*\s*\]', '', text)
        text = normalize_text(text)

        if node.name == 'h2':
            parts.append(f'## {text}')
            parts.append('')
        elif node.name == 'h3':
            parts.append(f'### {text}')
            parts.append('')
        elif node.name == 'h4':
            parts.append(f'#### {text}')
            parts.append('')
        elif node.name == 'p':
            parts.append(text)
            parts.append('')
        elif node.name == 'blockquote':
            quoted = '\n'.join([f'> {line}'.rstrip() for line in text.split('\n') if line.strip()])
            parts.append(quoted)
            parts.append('')
        elif node.name == 'pre':
            parts.append('```')
            parts.append(node.get_text('\n', strip=False).rstrip())
            parts.append('```')
            parts.append('')
        elif node.name in {'ul', 'ol'}:
            is_ordered = node.name == 'ol'
            items = [li.get_text(' ', strip=True) for li in node.find_all('li', recursive=False)]
            items = [normalize_text(re.sub(r'\[\s*\d+\s*\]', '', it)) for it in items if it.strip()]
            for i, it in enumerate(items, start=1):
                parts.append(f'{i}. {it}' if is_ordered else f'- {it}')
            parts.append('')

    md = '\n'.join(parts)
    md = normalize_text(md)

    # Cut typical low-value tails if present
    cutoff_markers = [
        '\n## Notes and references\n',
        '\n## Notes\n',
        '\n## References\n',
        '\n## Sources\n',
        '\n## External links\n',
    ]
    for marker in cutoff_markers:
        idx = md.find(marker)
        if idx != -1:
            md = md[:idx].rstrip() + '\n'
            break

    return md.strip() + '\n'


def replace_terms(text: str, terms_map: Dict[str, str]) -> str:
    # Replace longer phrases first to avoid partial overlaps
    items = sorted(terms_map.items(), key=lambda kv: len(kv[0]), reverse=True)

    for src, dst in items:
        # Match src as a token-like unit; keep possessive 's / ’s if present.
        pattern = re.compile(
            r'(?<!\w)(' + re.escape(src) + r")(’s|'s)?(?!\w)",
            flags=re.IGNORECASE,
        )

        def _repl(m: re.Match) -> str:
            suffix = m.group(2) or ''
            return dst + suffix

        text = pattern.sub(_repl, text)

    # Cleanup double spaces introduced by removals
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Download Fandom pages and build a private .md knowledge base with term replacement.')
    p.add_argument('--api-base', default='https://starwars.fandom.com/api.php', help='MediaWiki API endpoint, e.g. https://starwars.fandom.com/api.php')
    p.add_argument('--pages-file', default='', help='Path to file with page titles (one per line). If empty, uses DEFAULT_PAGES.')
    p.add_argument('--terms-map', default='terms_map.json', help='Path to terms_map.json')
    p.add_argument('--out-dir', default='knowledge_base', help='Output directory')
    p.add_argument('--sleep', type=float, default=0.8, help='Sleep between requests (seconds)')
    p.add_argument('--max-pages', type=int, default=0, help='If > 0, limit number of pages (useful for debug)')
    return p.parse_args()


def read_pages(pages_file: str) -> List[str]:
    if not pages_file:
        return DEFAULT_PAGES[:]
    path = Path(pages_file)
    raw = path.read_text(encoding='utf-8').splitlines()
    pages = []
    for line in raw:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        pages.append(line)
    return pages


def main() -> None:
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    terms_map_path = Path(args.terms_map)
    terms_map = load_json(terms_map_path)

    pages = read_pages(args.pages_file)
    if args.max_pages and args.max_pages > 0:
        pages = pages[: args.max_pages]

    failures: List[str] = []

    for idx, page in enumerate(pages, start=1):
        try:
            title, html = fetch_fandom_parse_html(args.api_base, page)
            md = html_to_markdown(title=title, html=html)
            md = replace_terms(md, terms_map)

            # Also replace title in filename (so filenames don't leak the original universe)
            safe_title = replace_terms(title, terms_map)
            filename = f'{slugify(safe_title)}.md'
            (out_dir / filename).write_text(md, encoding='utf-8')

            print(f'[{idx}/{len(pages)}] OK: {page} -> {filename}')
        except Exception as e:
            failures.append(page)
            print(f'[{idx}/{len(pages)}] FAIL: {page} ({e})')

        time.sleep(args.sleep)

    print('')
    print(f'Done. Saved: {len(pages) - len(failures)}; Failed: {len(failures)}')
    if failures:
        print('Failed pages:')
        for p in failures:
            print(f'- {p}')


if __name__ == '__main__':
    main()
