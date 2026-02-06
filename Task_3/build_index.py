import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_markdown_docs(kb_dir: Path) -> List:
    loader = DirectoryLoader(
        str(kb_dir),
        glob='**/*.md',
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'},
        show_progress=True,
        use_multithreading=True,
    )
    return loader.load()


def split_docs(docs: List, chunk_size: int, chunk_overlap: int) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=['\n## ', '\n### ', '\n#### ', '\n\n', '\n', ' ', ''],
    )
    return splitter.split_documents(docs)


def enrich_metadata(chunks: List) -> List:
    # Ensure we have stable ids and source info for citations
    # Metadata fields:
    # - source: file path
    # - chunk_id: int
    # - title: inferred from first markdown header if exists
    for i, d in enumerate(chunks):
        d.metadata = d.metadata or {}
        d.metadata['chunk_id'] = i

        # Normalize source path
        src = d.metadata.get('source') or d.metadata.get('file_path') or ''
        d.metadata['source'] = src

        # Infer title from first line "# ..."
        title = ''
        lines = (d.page_content or '').splitlines()
        if lines:
            first = lines[0].strip()
            if first.startswith('# '):
                title = first[2:].strip()
        d.metadata['title'] = title

        # Keep lightweight preview for debugging
        d.metadata['preview'] = (d.page_content or '')[:200].replace('\n', ' ')
    return chunks


def save_stats(out_dir: Path, stats: Dict) -> None:
    (out_dir / 'index_stats.json').write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Build FAISS index from knowledge_base/*.md using local HF embeddings.')
    p.add_argument('--kb-dir', default='knowledge_base', help='Path to directory with *.md docs')
    p.add_argument('--out-dir', default='vector_store', help='Directory to store FAISS index')
    p.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2', help='HF embedding model name')
    p.add_argument('--chunk-size', type=int, default=1200, help='Chunk size in characters (proxy for 500-1000 tokens)')
    p.add_argument('--chunk-overlap', type=int, default=150, help='Overlap in characters')
    p.add_argument('--k-test', type=int, default=5, help='Top-k for test queries')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kb_dir = Path(args.kb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    docs = load_markdown_docs(kb_dir)
    if not docs:
        raise RuntimeError(f'No .md documents found in {kb_dir.resolve()}')

    chunks = split_docs(docs, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    chunks = enrich_metadata(chunks)

    emb = HuggingFaceEmbeddings(
        model_name=args.model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )

    t1 = time.time()
    vs = FAISS.from_documents(chunks, emb)
    t2 = time.time()

    # Persist index
    vs.save_local(str(out_dir))

    stats = {
        'kb_dir': str(kb_dir),
        'out_dir': str(out_dir),
        'embedding_model': args.model,
        'embedding_dim': 384,  # for all-MiniLM-L6-v2
        'documents': len(docs),
        'chunks': len(chunks),
        'chunk_size_chars': args.chunk_size,
        'chunk_overlap_chars': args.chunk_overlap,
        'time_total_sec': round(time.time() - t0, 2),
        'time_embedding_and_index_sec': round(t2 - t1, 2),
    }
    save_stats(out_dir, stats)

    print('=== Index built ===')
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print('')
    print(f'Index saved to: {out_dir.resolve()}')
    print('Files: index.faiss, index.pkl, index_stats.json')


if __name__ == '__main__':
    main()
