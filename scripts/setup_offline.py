#!/usr/bin/env python3
"""Setup OFFLINE — use numa maquina COM internet para preparar tudo.

Baixa os pesos (LLM GGUF + embeddings), copia a pasta models/ e o corpus ja
indexado para um pendrive, e gera o pacote instalavel na maquina-alvo.

Opcoes:
  --baixar          baixa modelos para ./models (e p/ cache local)
  --pytorch         alternativa: baixa a versao PyTorch do LLM (~3 GB)
  --indexar         cria o indice RAG a partir de app/data/corpus/
  --pacote DIR      monta pasta autocontida p/ copiar ao PC sem internet
  --verificar       checa se este PC ja tem tudo pronto p/ rodar offline
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import config  # noqa: E402


def baixar_llm_gguf() -> None:
    from huggingface_hub import snapshot_download  # type: ignore

    print(f"[1/2] Baixando GGUF Q4_K_M de {config.LLM_REPO} ...")
    snapshot_download(
        repo_id=config.LLM_REPO,
        allow_patterns=[config.LLM_FILE],
        local_dir=str(config.MODELS_DIR),
        cache_dir=str(config.CACHE_DIR),
    )
    if not config.LLM_PATH.exists():
        raise SystemExit("Falha: arquivo GGUF nao apareceu em models/.")
    mb = config.LLM_PATH.stat().st_size / 1e6
    print(f"      OK: {config.LLM_PATH.name} ({mb:.0f} MB)")


def baixar_llm_pytorch() -> None:
    from huggingface_hub import snapshot_download  # type: ignore

    print("[*] Baixando pesos PyTorch de Qwen/Qwen2.5-1.5B-Instruct (~3 GB)...")
    snapshot_download(
        repo_id="Qwen/Qwen2.5-1.5B-Instruct",
        local_dir=str(config.MODELS_DIR / "Qwen2.5-1.5B-Instruct"),
        cache_dir=str(config.CACHE_DIR),
        allow_patterns=["*.json", "*.txt", "*.safetensors", "merges.txt", "vocab.json"],
    )
    print("      OK")


def baixar_embeddings() -> None:
    print("[2/2] Baixando modelo de embeddings intfloat/multilingual-e5-small ...")
    from sentence_transformers import SentenceTransformer  # type: ignore

    SentenceTransformer(config.EMBED_REPO, cache_folder=str(config.MODELS_DIR),
                        device="cpu")
    # Garante pasta com nome previsivel p/ o modo offline:
    src = next((p for p in config.MODELS_DIR.glob("*e5-small*")), None)
    if src and not config.EMBED_PATH.exists():
        target = config.MODELS_DIR / "multilingual-e5-small"
        if not target.exists():
            shutil.copytree(src, target)
    print("      OK")


def indexar() -> None:
    from retriever import LocalRetriever  # type: ignore

    r = LocalRetriever()
    n = r.build()
    size = (config.INDEX_DIR / "chunks.bin").stat().st_size / 1e6
    print(f"[RAG] {n} trechos indexados ({size:.1f} MB em app/data/index/chunks.bin)")


def verificar() -> bool:
    ok = True
    print("Verificacao de prontidao offline:")
    checks = [
        ("LLM GGUF", config.LLM_PATH.exists()),
        ("LLM PyTorch (alternativa)", (config.MODELS_DIR / "Qwen2.5-1.5B-Instruct").exists()),
        ("Embeddings", config.EMBED_PATH.exists()),
        ("Indice RAG", (config.INDEX_DIR / "chunks.bin").exists()),
    ]
    for name, good in checks:
        print(f"  [{'OK' if good else '--'}] {name}")
    if not (checks[0][1] or checks[1][1]):
        print("  !! Nenhum LLM baixado. Rode: python scripts/setup_offline.py --baixar")
        ok = False
    try:
        import llama_cpp  # noqa: F401  type: ignore
        print("  [OK] llama-cpp-python instalado")
    except ImportError:
        print("  [--] llama-cpp-python ausente (fallback PyTorch pode funcionar)")
    return ok


def montar_pacote(dest: Path) -> None:
    dest = Path(dest)
    print(f"Montando pacote autocontido em {dest} ...")
    dest.mkdir(parents=True, exist_ok=True)
    for item in ["app", "scripts", "requirements.txt", "INSTRUCOES.md"]:
        src = ROOT / item
        if src.is_dir():
            shutil.copytree(src, dest / item, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "hf_cache"))
        elif src.exists():
            shutil.copy2(src, dest / item)
    if config.MODELS_DIR.exists():
        shutil.copytree(config.MODELS_DIR, dest / "models", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("hf_cache", "*.zip"))
    total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e9
    print(f"Pacote pronto: {total:.2f} GB. Copie essa pasta para o PC sem internet.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baixar", action="store_true", help="baixa GGUF + embeddings")
    ap.add_argument("--pytorch", action="store_true", help="baixa tambem a versao PyTorch")
    ap.add_argument("--indexar", action="store_true", help="indexa app/data/corpus")
    ap.add_argument("--pacote", type=str, help="gera pasta autocontida p/ transferir")
    ap.add_argument("--verificar", action="store_true", help="checa prontidao offline")
    args = ap.parse_args()

    did = False
    if args.baixar:
        baixar_llm_gguf(); baixar_embeddings(); indexar_se_puder(); did = True
    if args.pytorch:
        baixar_llm_pytorch(); did = True
    if args.indexar:
        indexar(); did = True
    if args.pacote:
        montar_pacote(Path(args.pacote)); did = True
    if args.verificar or not did:
        sys.exit(0 if verificar() else 1)


def indexar_se_puder() -> None:
    try:
        if any(config.CORPUS_DIR.glob("*.txt")) or any(config.CORPUS_DIR.glob("*.md")):
            indexar()
        else:
            print("[RAG] corpus vazio — pulei a indexacao (coloque .txt em app/data/corpus/)")
    except Exception as e:
        print(f"[RAG] aviso: indexacao falhou ({e}); o chat funciona sem RAG")


if __name__ == "__main__":
    main()
