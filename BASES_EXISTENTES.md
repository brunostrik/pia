# Bases existentes para incorporar (sem GPU própria)

> Complemento de `ARQUITETURA.md`. Verificado em 2026-12-28 contra o Hugging Face Hub.
> Todas as bases recomendadas abaixo são **Apache-2.0** (uso comercial livre, fine-tuning permitido).

## Caminho recomendado: base pronta + RAG + ajuste leve via API

Você não precisa pré-treinar nada. O conhecimento científico e o português ficam
**na base + no RAG**; o seu "algoritmo próprio" passa a ser o que acontece
**em volta do modelo**: orquestração, retrieval, prompts pedagógicos e avaliação.

### 1. Base LLM (escolha uma)

| Modelo | Params | RAM Q4_K_M | PT-BR | Licença | Quando escolher |
|---|---|---|---|---|---|
| **Qwen2.5-1.5B-Instruct** | 1,5B | ~1,1 GB | forte (treinado multilíngue massivo) | Apache-2.0 | **Padrão**: melhor equilíbrio qualidade/CPU |
| SmolLM2-1.7B-Instruct | 1,7B | ~1,2 GB | bom | Apache-2.0 | Alternativa europeia, contexto 8k |
| Granite-3.1-2B-Instruct (IBM) | 2B | ~1,4 GB | razoável | Apache-2.0 | Se quiser comportamento mais "factual/contido" |
| Qwen2.5-0.5B-Instruct | 0,5B | ~0,4 GB | ok | Apache-2.0 | Máquinas muito fracas (2 GB RAM, Pi Zero-class) |
| SmolLM2-360M-Instruct | 0,36B | ~0,3 GB | fraco | Apache-2.0 | Só como fallback mínimo |

Orçamento em 4 GB RAM (Qwen2.5-1.5B Q4_K_M): pesos 1,1 GB + KV-cache 2k tokens
~0,3 GB + runtime/embeddings ~0,6 GB ≈ **2 GB**, folga confortável.

Baixe os GGUF já prontos: `bartowski/Qwen2.5-1.5B-Instruct-GGUF` ou
`Qwen/Qwen2.5-1.5B-Instruct-GGUF` → arquivo `...-Q4_K_M.gguf`, rodando com
`llama.cpp` / `ollama` / `LM Studio` (todos CPU-only).

### 2. Embeddings para o RAG (CPU)

- `intfloat/multilingual-e5-small` (118M, MIT) — padrão, boa cobertura PT.
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (218M) — alternativa.
- Banco: FAISS ou sqlite-vec, quantizado PQ → <100 MB para ~50–200 mil trechos.

### 3. Corpus PT-ciência para alimentar o RAG

- Wikipédia PT (dump oficial), Khan Academy PT (licença CC), Domínio Público/MEC,
  resumos SciELO (open access), apostilas licenciadas da sua instituição.
- Chunking de 300–500 tokens com sobreposição; metadados por disciplina
  (biologia, física, química, matemática) para filtrar a busca.

## Ajuste fino SEM GPU (se quiser personalizar além do RAG)

1. **API externa só no preparo de dados** (~US$ 5–20 no total):
   - Gerar/traduzir/adaptar 50–100k pares pergunta→resposta didática em PT
     usando DeepSeek-V3, Gemini Flash ou GPT-4o-mini via API.
   - Custo de um dataset desse porte: centenas de dólares no máximo, tipicamente <US$50
     com modelos baratos. Isso substitui 90% do valor do fine-tuning.
2. **QLoRA alugando GPU por hora** (opcional, ~US$ 15–40 o job inteiro):
   - Qwen2.5-1.5B-Instruct + dataset acima, 1× RTX 4090 (Vast.run/HF Spaces GPU),
     4–8 h via Unsloth. Resultado: estilo pedagógico consistentemente melhor.
   - Depois exportar merge → GGUF Q4_K_M e rodar localmente igual.
3. **Sem nenhum treino**: prompt-system bem projetado + few-shot dinâmico
   (exemplos recuperados do corpus por similaridade) já entrega a maior parte
   do ganho percebido para perguntas de ciências.

## O que permanece "seu" (diferenciação realista sem treino)

- Pipeline RAG científico em PT-BR com citação de fontes (reduz alucinação,
  requisito pedagógico).
- Estratégia de resposta socrática para estudantes (perguntas-guia, níveis de
  profundidade adaptativos) implementada na camada de orquestração.
- Avaliação própria: banco de 500+ perguntas de ciências com rubrica de correção
  (posso gerar a estrutura em `eval/`).
- A arquitetura Lusitano descrita em `ARQUITETURA.md` vira trilha de longo prazo:
  quando houver verba de GPU, faz-se continued pretraining na SmolLM2-1.7B-base
  com corpus PT pesado — mesma família de decisões de design.

## Requisitos mínimos revisados (versão sem treino)

| Item | Mínimo |
|---|---|
| Uso pelo estudante | CPU x86-64/ARM64, 4 GB RAM, 2 GB disco |
| Desenvolvimento | PC qualquer com internet (download ~1,2 GB) |
| Preparo de dataset | US$ 5–20 em API (ou grátis traduzindo/adaptando manualmente amostras) |
| Software | llama.cpp/Ollama + Python 3.11 + sentence-transformers + faiss-cpu |
| Opcional (QLoRA) | Aluguel de 1 GPU 24 GB por 4–8 h (~US$ 15–40) |
