"""Step 2 (Mac CPU is fine, about 12 GB RAM): T5 embeddings for every caption plus the negative prompt.

    python scripts/texloc/encode_prompts.py --manifest configs/texloc_clips.jsonl

Copy results/texloc/embeddings.pt to the GPU machine; generation then never loads T5.
"""
import argparse
from pathlib import Path

from texloc import store
from texloc.wan import MODEL_ID, NEGATIVE_PROMPT, encode_prompts, save_embeddings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="results/texloc")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    rows = store.read_manifest(args.manifest)
    texts = [r["caption"] for r in rows]
    emb = encode_prompts(texts + [NEGATIVE_PROMPT], args.model, device=args.device)
    path = Path(args.out) / "embeddings.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_embeddings(path, [r["id"] for r in rows], emb[:-1], emb[-1:], texts, NEGATIVE_PROMPT)
    print(f"{len(rows)} captions -> {path} {tuple(emb.shape)}")


if __name__ == "__main__":
    main()
