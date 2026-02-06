import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


SUPPORTED_EXT = {'.md', '.txt'}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_state(state_path: Path) -> Dict:
    if not state_path.exists():
        return {'files': {}}
    return json.loads(state_path.read_text(encoding='utf-8'))


def save_state(state_path: Path, state: Dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')


def scan_docs(src_dir: Path) -> Dict[str, Dict]:
    files: Dict[str, Dict] = {}
    for p in src_dir.rglob('*'):
        if not p.is_file():
            continue
        if p.suffix.lower() not in SUPPORTED_EXT:
            continue
        rel = str(p.relative_to(src_dir))
        files[rel] = {
            'sha256': sha256_file(p),
            'size': p.stat().st_size,
        }
    return files


def diff_state(old: Dict, new: Dict) -> Tuple[List[str], List[str], List[str]]:
    old_files = old.get('files', {})
    new_files = new.get('files', {})

    added = [k for k in new_files.keys() if k not in old_files]
    removed = [k for k in old_files.keys() if k not in new_files]
    changed = [k for k in new_files.keys() if k in old_files and new_files[k]['sha256'] != old_files[k]['sha256']]

    added.sort()
    removed.sort()
    changed.sort()
    return added, changed, removed


def load_all_documents(src_dir: Path) -> List:
    docs = []
    for p in src_dir.rglob('*'):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXT:
            continue
        loader = TextLoader(str(p), encoding='utf-8')
        loaded = loader.load()
        # enforce source metadata relative to docs/
        for d in loaded:
            d.metadata = d.metadata or {}
            d.metadata['source'] = str(p.relative_to(src_dir))
        docs.extend(loaded)
    return docs


def split_docs(docs: List, chunk_size: int, chunk_overlap: int) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=['\n## ', '\n### ', '\n#### ', '\n\n', '\n', ' ', ''],
    )
    chunks = splitter.split_documents(docs)

    # stable chunk ids (per run) + title inference
    for i, c in enumerate(chunks):
        c.metadata = c.metadata or {}
        c.metadata['chunk_id'] = i
        title = ''
        lines = (c.page_content or '').splitlines()
        if lines and lines[0].startswith('# '):
            title = lines[0][2:].strip()
        c.metadata['title'] = title
    return chunks


def build_faiss_index(chunks: List, embed_model: str, out_dir: Path) -> None:
    emb = HuggingFaceEmbeddings(
        model_name=embed_model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    vs = FAISS.from_documents(chunks, emb)
    out_dir.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(out_dir))


def append_json_log(log_path: Path, record: Dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Daily KB -> chunks -> embeddings -> FAISS index update with logging.')
    p.add_argument('--src', default='docs', help='Source directory with live docs (md/txt)')
    p.add_argument('--index-dir', default='vector_store', help='FAISS output directory')
    p.add_argument('--state', default='state/index_state.json', help='State file with hashes')
    p.add_argument('--log', default='logs/index_update.jsonl', help='JSONL log file')
    p.add_argument('--embed-model', default='sentence-transformers/all-MiniLM-L6-v2', help='Embedding model')
    p.add_argument('--chunk-size', type=int, default=1200, help='Chunk size in characters')
    p.add_argument('--chunk-overlap', type=int, default=150, help='Chunk overlap in characters')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src_dir = Path(args.src)
    index_dir = Path(args.index_dir)
    state_path = Path(args.state)
    log_path = Path(args.log)

    start = time.time()
    record = {
        'ts_start': utc_now_iso(),
        'src': str(src_dir),
        'index_dir': str(index_dir),
        'status': 'started',
        'added_files': 0,
        'changed_files': 0,
        'removed_files': 0,
        'chunks': 0,
        'errors': [],
    }

    try:
        src_dir.mkdir(parents=True, exist_ok=True)

        old_state = load_state(state_path)
        new_files = scan_docs(src_dir)
        new_state = {'files': new_files, 'updated_at': utc_now_iso()}

        added, changed, removed = diff_state(old_state, new_state)
        record['added_files'] = len(added)
        record['changed_files'] = len(changed)
        record['removed_files'] = len(removed)

        # Nothing changed => log and exit cleanly
        if not added and not changed and not removed:
            record['status'] = 'no_changes'
            record['ts_end'] = utc_now_iso()
            record['duration_sec'] = round(time.time() - start, 2)
            append_json_log(log_path, record)
            return

        # Rebuild index from all docs for consistency (FAISS update/delete is non-trivial)
        docs = load_all_documents(src_dir)
        chunks = split_docs(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        record['chunks'] = len(chunks)

        build_faiss_index(chunks, embed_model=args.embed_model, out_dir=index_dir)

        save_state(state_path, new_state)

        record['status'] = 'updated'
        record['ts_end'] = utc_now_iso()
        record['duration_sec'] = round(time.time() - start, 2)
        append_json_log(log_path, record)

    except Exception as e:
        record['status'] = 'failed'
        record['errors'].append(str(e))
        record['ts_end'] = utc_now_iso()
        record['duration_sec'] = round(time.time() - start, 2)
        append_json_log(log_path, record)
        raise


if __name__ == '__main__':
    main()
