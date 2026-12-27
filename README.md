# Lusitano-700M — LLM pequeno para estudantes de ciências em português

Objetivo: IA generativa de texto, **treinada do zero com arquitetura própria**, focada em
perguntas/respostas de ciências em português, rodando **em CPU com 4 GB de RAM**.

## Arquivos
| Arquivo | Conteúdo |
|---|---|
| `ARQUITETURA.md` | Decisões de arquitetura, especificação, orçamento de RAM, requisitos e plano de dados/treino |
| `model.py` | Implementação PyTorch de referência (GQA + SWA híbrido + SwiGLU + RoPE + QK-Norm) — testável |
| `train_config.yaml` | Hiperparâmetros de tokenizador, pré-treino, SFT, DPO e export GGUF |
| `requirements.txt` | Dependências |

## Smoke test
```bash
pip install torch
python model.py
# -> Parâmetros Lusitano-700M (analítico): ~644 M
# -> mini instância da mesma arquitetura: forward+loss+generate OK
```

## Resumo da recomendação
- **Modelo denso ~0,64 B parâmetros**, decoder-only Transformer com attention híbrida
  (sliding-window + global), GQA 4:1, SwiGLU, RMSNorm/QK-Norm, RoPE, vocabulário 32k
  SentencePiece treinado em português.
- **Inferência**: GGUF Q4_K_M (~0,4 GB) via llama.cpp → cabe folgado em 4 GB de RAM, sem GPU.
- **Treino**: 1 GPU 24 GB alugada por ~3–5 dias (pré-treino em ~18B tokens PT+ciência),
  depois SFT (~100k pares) e DPO (~10k triplas).
- **Produto**: RAG leve com material didático licenciado para reduzir alucinação científica.

Veja `ARQUITETURA.md` para a justificativa completa e os riscos/mitigações.

- `BASES_EXISTENTES.md` — bases prontas (Apache-2.0) + RAG + ajuste sem GPU


---

## 🆕 Implementação: assistente offline (sem necessidade de treinar)

Pasta `app/` + `scripts/`: chat em português para estudantes de ciências,
base Qwen2.5-1.5B-Instruct (Apache-2.0) + RAG local, rodando 100% em CPU com
4 GB de RAM e **totalmente isolado da internet após a instalação**.

```bash
# numa máquina COM internet (uma vez só):
pip install -r requirements-app.txt
python scripts/setup_offline.py --baixar          # baixa pesos + indexa corpus
python scripts/setup_offline.py --pacote ../pacote  # gera pasta p/ copiar

# na máquina do aluno (SEM internet):
python scripts/setup_offline.py --verificar
python app/interface.py                           # chat no terminal
python app/web.py                                 # ou chat no navegador (localhost)
```

Instalação detalhada por sistema operacional: **`INSTRUCOES.md`**.
