"""Motor de inferencia - 100% local, sem rede.

Dois backends para o MESMO modelo Qwen2.5-1.5B-Instruct (Apache-2.0):

1. Backend GGUF (preferido, leve): llama-cpp-python + arquivo .gguf Q4_K_M
   em models/. RAM ~1,3 GB, rapido em CPU fraca.

2. Backend PyTorch (fallback): transformers + pesos em
   models/Qwen2.5-1.5B-Instruct/. Mais RAM (~3,2 GB), util se a compilacao
   do llama.cpp falhar na maquina.

A selecao e automatica. Nada aqui acessa a internet: HF_HUB_OFFLINE=1 e
forcado antes de qualquer import do ecossistema HuggingFace, e todos os
caminhos apontam para a pasta local models/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Forca modo offline ANTES de importar transformers/huggingface_hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

# Tokens especiais ChatML (montados por concatenacao para evitar ambiguidade).
LT = chr(60)  # sinal de menor, montado assim para clareza
IM_START = LT + "|im_start|>"
IM_END = LT + "|im_end|>"


def to_chatml(messages: list[dict]) -> str:
    """Serializa [{role, content}, ...] no formato ChatML do Qwen."""
    parts = []
    for m in messages:
        parts.append(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n")
    parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


class LocalLLM:
    """Interface unica para os dois backends."""

    def __init__(self) -> None:
        self.backend: str | None = None
        self._llm = None      # llama_cpp.Llama
        self._pipe = None     # transformers.pipeline
        self.last_error: str = ""

    # ------------------------------------------------------------ deteccao
    def load(self) -> str:
        """Carrega o melhor backend disponivel. Retorna 'gguf' ou 'pytorch'."""
        errs: list[str] = []

        # ---- 1) GGUF via llama-cpp-python --------------------------------
        if config.LLM_PATH.exists():
            try:
                from llama_cpp import Llama  # type: ignore

                self._llm = Llama(
                    model_path=str(config.LLM_PATH),
                    n_ctx=config.N_CTX,
                    n_threads=config.N_THREADS,
                    n_gpu_layers=config.N_GPU_LAYERS,  # 0 => CPU puro
                    verbose=False,
                )
                self.backend = "gguf"
                return self.backend
            except Exception as e:  # ImportError ou falha de carga
                errs.append(f"GGUF: {type(e).__name__}: {e}")
        else:
            errs.append(f"GGUF: arquivo ausente ({config.LLM_PATH.name})")

        # ---- 2) PyTorch via transformers ---------------------------------
        model_dir = config.MODELS_DIR / "Qwen2.5-1.5B-Instruct"
        if model_dir.exists():
            try:
                import torch  # type: ignore
                from transformers import pipeline  # type: ignore

                torch.set_num_threads(config.N_THREADS)
                self._pipe = pipeline(
                    "text-generation",
                    model=str(model_dir),
                    device=-1,                  # forca CPU
                    torch_dtype=torch.float32,  # fp32 p/ estabilidade
                )
                self.backend = "pytorch"
                return self.backend
            except Exception as e:
                errs.append(f"PyTorch: {type(e).__name__}: {e}")
        else:
            errs.append("PyTorch: pasta models/Qwen2.5-1.5B-Instruct ausente")

        self.last_error = " | ".join(errs)
        raise RuntimeError(
            "Nenhum backend local disponivel. Rode `python scripts/setup_offline.py --baixar` "
            "num PC com internet e copie a pasta models/ para ca. Detalhes: " + self.last_error
        )

    # ---------------------------------------------------------- geracao
    @staticmethod
    def _strip_stop(text: str) -> str:
        """Corta a geracao no primeiro token de parada."""
        for stop in (IM_END, IM_START):
            i = text.find(stop)
            if i != -1:
                text = text[:i]
        return text.strip()

    def generate(self, prompt_chatml: str, max_tokens: int | None = None) -> str:
        """Recebe o prompt ja serializado em ChatML; devolve so o texto gerado."""
        max_tokens = max_tokens or config.MAX_TOKENS_REPLY

        if self.backend == "gguf":
            out = self._llm.create_completion(
                prompt=prompt_chatml,
                max_tokens=max_tokens,
                temperature=config.TEMPERATURE,
                top_p=config.TOP_P,
                stop=[IM_END],
            )
            return self._strip_stop(out["choices"][0]["text"])

        if self.backend == "pytorch":
            out = self._pipe(
                prompt_chatml,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=config.TEMPERATURE,
                top_p=config.TOP_P,
                eos_token_id=self._pipe.tokenizer.convert_tokens_to_ids(IM_END),
                pad_token_id=self._pipe.tokenizer.eos_token_id,
                return_full_text=False,
            )
            return self._strip_stop(out[0]["generated_text"])

        raise RuntimeError("Backend nao carregado - chame load() antes.")
