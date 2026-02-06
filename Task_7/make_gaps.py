import argparse
import re
import shutil
from pathlib import Path
from typing import List, Tuple


DEFAULT_TERMS = [
    'Void Spindle',  # бывш. Death Star
    'Varr Dexar',    # бывш. Darth Vader
    'Lumen Tide',    # бывш. the Force
]


def read_title(md_path: Path) -> str:
    try:
        first = md_path.read_text(encoding='utf-8').splitlines()[0].strip()
    except Exception:
        return ''
    return first[2:].strip() if first.startswith('# ') else ''


def move_entity_docs(kb_dir: Path, removed_dir: Path, terms: List[str]) -> List[str]:
    removed_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for p in kb_dir.rglob('*.md'):
        if '_removed' in p.parts:
            continue
        title = read_title(p)
        if any(t.lower() == title.lower() for t in terms):
            dst = removed_dir / p.name
            shutil.move(str(p), str(dst))
            moved.append(str(p.relative_to(kb_dir)))
    return moved


def purge_mentions(kb_dir: Path, terms: List[str]) -> Tuple[int, int]:
    files_touched = 0
    replacements = 0

    patterns = [re.compile(re.escape(t), flags=re.IGNORECASE) for t in terms]

    for p in kb_dir.rglob('*.md'):
        if '_removed' in p.parts:
            continue
        txt = p.read_text(encoding='utf-8')
        new_txt = txt
        for pat in patterns:
            new_txt, n = pat.subn('[[MISSING]]', new_txt)
            replacements += n

        if new_txt != txt:
            p.write_text(new_txt, encoding='utf-8')
            files_touched += 1

    return files_touched, replacements


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Create artificial gaps in KB by removing key entities.')
    ap.add_argument('--kb-dir', default='knowledge_base')
    ap.add_argument('--removed-dir', default='knowledge_base/_removed')
    ap.add_argument('--terms', default=','.join(DEFAULT_TERMS), help='Comma-separated list of entity titles')
    ap.add_argument('--purge', action='store_true', help='Replace mentions in remaining docs with [[MISSING]]')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    kb_dir = Path(args.kb_dir)
    removed_dir = Path(args.removed_dir)
    terms = [t.strip() for t in args.terms.split(',') if t.strip()]

    moved = move_entity_docs(kb_dir, removed_dir, terms)
    print(f'moved_entity_docs={len(moved)}')
    for m in moved:
        print(f'- {m}')

    if args.purge:
        files_touched, replacements = purge_mentions(kb_dir, terms)
        print(f'purge_files_touched={files_touched} replacements={replacements}')


if __name__ == '__main__':
    main()
