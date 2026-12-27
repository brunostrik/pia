"""Nucleo do assistente: RAG + LLM local, com historico. 100% offline.

Uso programatico:
    from chat import Assistant
    a = Assistant()          # carrega backend + indice
    reply, sources = a.ask("O que e fotossintese?", history=[])
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from engine import LocalLLM, to_chatml  # noqa: E402
from retriever import LocalRetriever  # noqa: E402

MAX_HISTORY_TURNS = 6   # quantas perguntas anteriores entram no prompt


class Assistant:
    def __init__(self, verbose: bool = True) -> None:
        self.verbose = verbose
        self.llm = LocalLLM()
        backend = self.llm.load()
        self.retriever = LocalRetriever()
        if not self.retriever.load():
            idx = config.INDEX_DIR / "chunks.bin"
            if verbose:
                print(f"[aviso] indice RAG ausente ({idx.name}). "
                      "Respostas sairao sem citacao de fontes. "
                      "Rode scripts/setup_offline.py --indexar.")

    # ------------------------------------------------------------- helpers
    def _system_prompt(self, question: str) -> tuple[str, list]:
        results = []
        if self.retriever.ready:
            try:
                results = self.retriever.search(question, k=config.TOP_K)
            except Exception as e:
                if self.verbose:
                    print(f"[aviso] busca RAG falhou: {e}")
        if results:
            ctx = self.retriever.context_block(results)
            system = (config.SYSTEM_PROMPT
                      + "\n\nTRECHOS DE REFERENCIA (use-os e cite as fontes):\n" + ctx)
        else:
            system = (config.SYSTEM_PROMPT
                      + "\n\n(Nenhum trecho da base de referencia foi encontrado para "
                        "esta pergunta. Responda com seu conhecimento e diga que nao ha "
                        "fonte local.)")
        return system, results

    @staticmethod
    def _trim_history(history: list[dict]) -> list[dict]:
        return history[-2 * MAX_HISTORY_TURNS:]

    # ----------------------------------------------------------------- API
    def ask(self, question: str, history: list[dict] | None = None
            ) -> tuple[str, list]:
        """Responde `question` dado o historico [(role, content), ...].

        Retorna (resposta, lista_de_fontes_usadas).
        """
        system, results = self._system_prompt(question)
        messages = [{"role": "system", "content": system}]
        messages += self._trim_history(history or [])
        messages.append({"role": "user", "content": question})

        answer = self.llm.generate(to_chatml(messages)).strip()
        sources = sorted({src for _, src in [("", r[2]) for r in results]} - {""}) \
            if results else []
        return answer, sources
