"""RAG cientifico 100% local.

- Ingere arquivos .txt/.md da pasta app/data/corpus/ (cada arquivo vira um
  "documento"; o nome do arquivo e usado como rotulo da fonte).
- Divide em chunks com sobreposicao, indexa com o modelo de embeddings
  multilingual-e5-small (118M, MIT) e faz busca por similaridade de cosseno.
- O indice e persistido em binario proprio (.bin) para nao depender de FAISS
  nem de pickle — funciona ate em maquinas minimalistas.

Tudo offline: os pesos do embedder ficam em models/multilingual-e5-small/.
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

INDEX_FILE = config.INDEX_DIR / "chunks.bin"


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Corta por paragrafos e acumula ate ~`size` caracteres, com sobreposicao."""
    text = " ".join(text.split())          # normaliza espacos/quebras
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):                # tenta cortar em limite de frase
            for sep in (". ", "! ", "? ", "; ", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + 1
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class LocalRetriever:
    def __init__(self) -> None:
        self._enc = None                   # SentenceTransformer (lazy)
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.vecs = None                   # numpy (n, d), normalizado
        self.ready = False

    # -------------------------------------------------------- embedder
    def _encoder(self):
        if self._enc is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            local = str(config.EMBED_PATH)
            src = local if config.EMBED_PATH.exists() else config.EMBED_REPO
            self._enc = SentenceTransformer(src, device="cpu")
        return self._enc

    # -------------------------------------------------------- construcao
    def build(self) -> int:
        """Le app/data/corpus/, indexa tudo e salva INDEX_FILE. Retorna n chunks."""
        import numpy as np  # type: ignore

        files = sorted(
            p for p in config.CORPUS_DIR.glob("*")
            if p.suffix.lower() in (".txt", ".md") and p.is_file()
        )
        if not files:
            raise RuntimeError(
                f"Nenhum arquivo .txt/.md em {config.CORPUS_DIR}. "
                "Coloque seu material didatico la e rode setup_offline.py --indexar."
            )

        texts, sources = [], []
        for p in files:
            raw = p.read_text(encoding="utf-8", errors="ignore")
            label = p.stem
            for ch in _chunk_text(raw, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                texts.append(ch)
                sources.append(label)

        enc = self._encoder()
        embs = enc.encode(
            ["passage: " + t for t in texts],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        mat = np.asarray(embs, dtype="float32")

        # ---- serializacao propria: magic | n | dim | fontes | chunks | vetores
        INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(INDEX_FILE, "wb") as f:
            f.write(b"LUSRAG01")
            f.write(struct.pack("<II", len(texts), mat.shape[1]))
            for s, t in zip(sources, texts):
                sb, tb = s.encode("utf-8"), t.encode("utf-8")
                f.write(struct.pack("<I", len(sb)) + sb)
                f.write(struct.pack("<I", len(tb)) + tb)
            f.write(mat.tobytes(order="C"))

        self.chunks, self.sources, self.vecs = texts, sources, mat
        self.ready = True
        return len(texts)

    # ---------------------------------------------------------- carga
    def load(self) -> bool:
        """Carrega o indice salvo. Retorna False se nao existir."""
        import numpy as np  # type: ignore

        if not INDEX_FILE.exists():
            return False
        with open(INDEX_FILE, "rb") as f:
            magic = f.read(8)
            if magic != b"LUSRAG01":
                return False
            n, d = struct.unpack("<II", f.read(8))
            sources, chunks = [], []
            for _ in range(n):
                (ls,) = struct.unpack("<I", f.read(4))
                sources.append(f.read(ls).decode("utf-8"))
                (lt,) = struct.unpack("<I", f.read(4))
                chunks.append(f.read(lt).decode("utf-8"))
            mat = np.frombuffer(f.read(), dtype="float32").reshape(n, d).copy()
        self.chunks, self.sources, self.vecs = chunks, sources, mat
        self.ready = True
        return True

    # ----------------------------------------------------------- busca
    def search(self, query: str, k: int | None = None) -> list[tuple[float, str, str]]:
        """Retorna [(score, texto, fonte)] dos k trechos mais similares."""
        if not self.ready:
            return []
        import numpy as np  # type: ignore

        k = k or config.TOP_K
        q = self._encoder().encode(
            ["query: " + query], normalize_embeddings=True, show_progress_bar=False
        )
        sims = np.asarray(q, dtype="float32") @ self.vecs.T   # cosseno
        idx = np.argsort(-sims[0])[:k]
        return [(float(sims[0][i]), self.chunks[i], self.sources[i]) for i in idx]

    def context_block(self, results: list[tuple[float, str, str]]) -> str:
        """Formata os trechos para injetar no prompt do sistema."""
        lines = []
        for rank, (score, text, source) in enumerate(results, 1):
            lines.append(f"[{rank}] (fonte: {source}; relevancia {score:.2f})\n{text}")
        return "\n\n".join(lines)
