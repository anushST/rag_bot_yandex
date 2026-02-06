import argparse
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Query FAISS index built from KB.')
    p.add_argument('--index-dir', default='vector_store', help='Directory where FAISS index is stored')
    p.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2', help='HF embedding model name')
    p.add_argument('--q', required=True, help='Query text')
    p.add_argument('--k', type=int, default=5, help='Top-k')
    return p.parse_args()


def main() -> None:
    args = parse_args()
    index_dir = Path(args.index_dir)

    emb = HuggingFaceEmbeddings(
        model_name=args.model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )

    vs = FAISS.load_local(str(index_dir), emb, allow_dangerous_deserialization=True)
    results = vs.similarity_search(args.q, k=args.k)

    for i, doc in enumerate(results, start=1):
        meta = doc.metadata or {}
        print(f'\n--- Result {i} ---')
        print(f"source: {meta.get('source')}")
        print(f"title: {meta.get('title')}")
        print(f"chunk_id: {meta.get('chunk_id')}")
        print(f"preview: {(doc.page_content[:400] + '...').replace(chr(10), ' ')}")


if __name__ == '__main__':
    main()
