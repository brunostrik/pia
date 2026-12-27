"""Configurações do app — tudo centralizado aqui.

IMPORTANTE: nenhuma constante daqui exige internet em tempo de execução.
O download acontece uma única vez, no `setup_offline.py`.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- caminhos
APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODELS_DIR = ROOT_DIR / "models"          # pesos baixados (fora do Git)
CACHE_DIR = MODELS_DIR / "hf_cache"       # cache local do HuggingFace
DATA_DIR = APP_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"           # .txt/.md em português p/ RAG
INDEX_DIR = DATA_DIR / "index"             # índice vetorial serializado

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# ------------------------------------------------------- modelo de linguagem
# Base recomendada: Apache-2.0, forte em português, roda em CPU com 4 GB RAM.
LLM_REPO = os.environ.get("LUSITANO_LLM", "Qwen/Qwen2.5-1.5B-Instruct-GGUF")
LLM_FILE = os.environ.get("LUSITANO_LLM_FILE", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
LLM_PATH = MODELS_DIR / LLM_FILE

# Alternativa (se preferir rodar via transformers/pytorch em vez de llama.cpp):
LLM_PYTORCH_REPO = "Qwen/Qwen2.5-1.5B-Instruct"

# ------------------------------------------------------ modelo de embeddings
EMBED_REPO = "intfloat/multilingual-e5-small"   # 118M params, MIT, ~46 MB
EMBED_PATH = MODELS_DIR / "multilingual-e5-small"

# ------------------------------------------------------------- runtime CPU
N_THREADS = max(1, min(os.cpu_count() or 4, 8))     # não sufocar máquinas fracas
N_CTX = 3072            # janela de contexto no llama.cpp (prompt+resposta)
N_GPU_LAYERS = 0        # 0 = 100% CPU (sem GPU nenhuma)

MAX_TOKENS_REPLY = 512  # limite de tokens gerados por resposta
TEMPERATURE = 0.6
TOP_P = 0.9

# --------------------------------------------------------------------- RAG
TOP_K = 4               # trechos recuperados injetados no prompt
CHUNK_SIZE = 420        # caracteres por trecho (~100-130 tokens PT)
CHUNK_OVERLAP = 60      # sobreposição entre trechos vizinhos

# ------------------------------------------------------------ persona docente
SYSTEM_PROMPT = """Você é a Lusitana, uma assistente de IA que explica ciências \
(biologia, física, química, matemática, astronomia, geologia e ecologia) para \
estudantes de língua portuguesa, com linguagem clara, correta e didática.

Regras obrigatórias:
- Responda SEMPRE em português do Brasil, salvo pedido explícito contrário.
- Use os TRECHOS DE REFERÊNCIA fornecidos quando existirem; eles têm prioridade \
sobre sua memória. Ao usá-los, cite a fonte entre colchetes, ex.: [Wikipedia: Fotossíntese].
- Se os trechos forem insuficientes ou contraditórios, diga isso com honestidade e \
então explique com seu próprio conhecimento, sinalizando "Fora da base de referência:".
- Adote estilo socrático: quando fizer sentido, termine com UMA pergunta-guia que \
estimule o raciocínio do estudante (não faça isso em respostas muito curtas).
- Nunca invente números, fórmulas, datas ou citações. Se não souber, admita.
- Matemática: escreva contas passo a passo, sem LaTeX cru, usando símbolos simples.
- Mantenha respostas entre 3 e 12 frases, adaptando ao nível da pergunta."""
