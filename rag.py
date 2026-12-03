"""rag.py -- chunking, a ChromaDB index, retrieval and grounded answering over the five policy files.
Shared by part_d_rag.py (task 4) and copilot.py (task 5)."""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

import llm_client

POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32            # rejection threshold; part_d_rag.py derives it from the two similarity ranges and reports the margin
_EMBEDDER = {}              # cache, so the embedding model is loaded only once


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks. Chunks start at 0, size-overlap, 2*(size-overlap), ... and each is
    text[start:start+size]. A start position is used only while start + overlap < len(text), so the last chunk
    never consists only of text that the previous chunk already covered."""
    chunks, start, step = [], 0, size - overlap
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def get_embedder():
    """Return (embedding_function, description). Uses sentence-transformers all-MiniLM-L6-v2 when PyTorch is available,
    otherwise Chroma's ONNX build of the same model (the README states which one was used)."""
    if not _EMBEDDER:
        try:
            _EMBEDDER["ef"] = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            _EMBEDDER["name"] = "SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)"
        except Exception as err:                                   # PyTorch or sentence-transformers missing
            print("sentence-transformers unavailable, using ONNXMiniLM_L6_V2 instead:", type(err).__name__)
            _EMBEDDER["ef"] = embedding_functions.ONNXMiniLM_L6_V2()
            _EMBEDDER["name"] = "ONNXMiniLM_L6_V2"
    return _EMBEDDER["ef"], _EMBEDDER["name"]


def _create_collection(client, name, ef):
    """Create a collection that uses COSINE distance explicitly (Chroma's generic default is squared L2)."""
    try:
        return client.create_collection(name=name, embedding_function=ef, configuration={"hnsw": {"space": "cosine"}})
    except TypeError:                                              # older Chroma versions have no `configuration` argument
        return client.create_collection(name=name, embedding_function=ef, metadata={"hnsw:space": "cosine"})


def context_block(chunks):
    """Format retrieved chunks: each preceded by [file name] on its own line, separated by blank lines."""
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)


class PolicyIndex:
    """An in-memory ChromaDB collection holding the chunks of every policy file."""

    def __init__(self, size=400, overlap=60):
        """Chunk the five policy files, embed the chunks and store them with metadata {source, chunk}."""
        ef, self.embedder_name = get_embedder()
        self.size, self.overlap = size, overlap
        ids, docs, metas = [], [], []
        for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
            source = os.path.basename(path)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for i, chunk in enumerate(chunk_text(text, size, overlap)):
                ids.append(f"{source}::{i}")
                docs.append(chunk)
                metas.append({"source": source, "chunk": i})
        self.chunk_counts = {m["source"]: 0 for m in metas}
        for m in metas:
            self.chunk_counts[m["source"]] += 1
        self.client = chromadb.Client()
        self.collection = _create_collection(self.client, f"policy_{size}_{overlap}", ef)
        self.collection.add(ids=ids, documents=docs, metadatas=metas)

    def retrieve(self, query, k=3):
        """Return the k most similar chunks as dictionaries with source, similarity (1 - cosine distance) and text."""
        res = self.collection.query(query_texts=[query], n_results=k)
        return [{"source": m["source"], "chunk": m["chunk"], "similarity": 1 - d, "text": t}
                for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]

    def answer(self, question, threshold=None, bypass_threshold=False):
        """Grounded answer. If the best similarity is below the threshold, return the fixed fallback sentence WITHOUT
        calling the model. Otherwise send the top-3 chunks as context and return (answer text, list of source files)."""
        threshold = THRESHOLD if threshold is None else threshold
        chunks = self.retrieve(question, k=3)
        if not bypass_threshold and chunks[0]["similarity"] < threshold:
            return FALLBACK, []
        system = ("POLICY ASSISTANT. Answer the question using only the context below. "
                  "If the context does not contain the answer, say you do not have enough information.")
        user = f"CONTEXT:\n{context_block(chunks)}\nQUESTION:\n{question}"
        reply = llm_client.call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}])
        return reply, [c["source"] for c in chunks]


def ungrounded_answer(question):
    """The ungrounded comparison: no context, no instruction to stay inside it, no threshold."""
    return llm_client.call_llm([{"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
                                {"role": "user", "content": question}])
