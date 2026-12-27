"""Interface de linha de comando (padrao) — roda em qualquer terminal,
sem navegador, sem servidor, sem internet.

Comandos durante a conversa:
  /ajuda     mostra os comandos
  /fontes    mostra as fontes do ultimo RAG
  /limpar    zera o historico da conversa
  /sair      encerra (tambem Ctrl+C ou Ctrl+D)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

BANNER = r"""
=========================================================
  LUSITANA  -  assistente de ciencias em portugues
  100%% local: nenhum acesso a internet sera feito.
  Backend: llama.cpp/GGUF ou PyTorch (CPU).
=========================================================
""".replace("%%", "%")

AJUDA = """
Comandos:
  /ajuda    esta lista
  /fontes   fontes recuperadas da ultima resposta
  /limpar   comeca uma nova conversa
  /sair     encerra
Digite sua pergunta de ciencias e pressione Enter.
"""


def main() -> int:
    print(BANNER)
    print("Carregando modelo local (pode levar ~10-30 s na primeira vez)...")
    try:
        from chat import Assistant
        bot = Assistant()
    except RuntimeError as e:
        print("\nERRO:", e)
        print("Veja INSTRUCOES.md, secao 'Instalacao'.")
        return 1

    print(f"Pronto! Backend: {bot.llm.backend} | threads CPU: {config.N_THREADS} "
          f"| corpus RAG: {'sim' if bot.retriever.ready else 'nao indexado'}")
    print(AJUDA)

    history: list[dict] = []
    last_sources: list = []
    while True:
        try:
            q = input("\nVoce: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAte logo!")
            break
        if not q:
            continue
        if q.lower() in ("/sair", "/exit", "/quit"):
            print("Ate logo!")
            break
        if q.lower() == "/ajuda":
            print(AJUDA)
            continue
        if q.lower() == "/limpar":
            history.clear()
            print("(conversa zerada)")
            continue
        if q.lower() == "/fontes":
            print("\n".join(" - " + s for s in last_sources) or "(nenhuma fonte no ultimo RAG)")
            continue

        print("Lusitana: pensando...", flush=True)
        try:
            answer, sources = bot.ask(q, history)
        except Exception as e:
            print(f"(erro ao gerar: {type(e).__name__}: {e})")
            continue
        last_sources = sources
        print("\nLusitana:\n" + answer)
        if sources:
            print("\n(fontes locais: " + ", ".join(sources) + ")")
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": answer})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
