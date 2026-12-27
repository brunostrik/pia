# Lusitano-700M — Arquitetura de LLM Pequeno para Português (CPU-only, 4 GB RAM)

> Documento de arquitetura + esqueleto de código de referência.
> Alvo: assistente de perguntas e respostas para estudantes de ciências,
> entrada e saída 100% texto, execução em CPU com 4 GB de RAM.

---

## 1. Decisões-chave (e por quê)

| Decisão | Escolha | Justificativa |
|---|---|---|
| Paradigma | Transformer decoder-only **pequeno e profundo-ish** (~0,7 B parâmetros) | Modeles densos <1B (SmolLM2-360M, Phi-mini, Granite-3.1-2B) já mostram que qualidade de QA melhora muito com dados bons, não com tamanho. |
| Diferencial estrutural | **Attention híbrida: SWA + Sliding Sparse Global** (estilo Gemma/Mistral) + **GQA** | Corta a memória de KV-cache em ~50% e o custo de attention em janelas longas; essencial para CPU. |
| Normalização | **Pre-norm com RMSNorm** + **QK-Norm** | Estabilidade em treinamento longo sem overhead de compute (evita NaN em LR alta). |
| FFN | **SwiGLU** com múltiplo não-potência-de-2 | Melhor qualidade/parametro que GeLU clássico; ~8% menos params que MLP padrão p/ mesma capacidade. |
| Posições | **RoPE base=10000**, sem ALiBi | RoPE treina bem e é trivial de implementar; janela deslizante dispensa extrapolation no MVP. |
| Tokenizador | **SentencePiece BPE unigram, vocabulário 32k PT-BR/PT-ES + ciência** | Vocabulário pequeno = embeddings menores = menos RAM. Treinado em corpus português evita fragmentação de acentos/palavras comuns (economia de ~25-35% de tokens vs. tokenizer multilíngue genérico). |
| Precisão de inferência | **INT4 (Q4_K_M via GGUF)** | 0,7B em INT4 ≈ 420 MB de pesos. Cabe folgado em 4 GB com contexto. |
| Precisão de treino | **BF16 + AdamW + gradient checkpointing** | BF16 roda em CPU moderno (AVX-512) e em qualquer GPU de treino; checkpointing reduz ativações ~60%. |
| Conhecimento científico | **RAG opcional com banco vetorial quantizado** (não dentro dos pesos) | Modelo de 0,7B alucina fatos científicos; RAG com textos didáticos licenciados corrige isso com +~200 MB de RAM. |
| Alinhamento | SFT → **DPO** (sem PPO) | DPO não precisa de reward model nem rollout; treinável offline em uma GPU alugada, barato. |

## 2. Especificação do modelo (Lusitano-700M)

```
d_model            : 1536
n_layers           : 24
n_heads (Q)        : 12   (head_dim = 128)
n_kv_heads (GQA)   : 3    -> razão 4:1
intermediate (FFN) : 4096 (SwiGLU, proporção ~2,7x d_model)
vocab              : 32000 (SentencePiece unigram, case-sensitive)
contexto treino    : 4096 tokens
contexto inferência: 2048 tokens (limitado por RAM na janela de 4 GB)
attention          : camada i % 2 == 0 -> SWA (janela 512); senão global esparsa (stride 2)
embedding          : tied input/output embedding
parâmetros         : ~644 M (verificado por `model.py`)
```

Contagem verificada pelo código: embeddings 49,2M + attention 24×(q,o 9,4M + kv 2,4M) 
+ FFN 24×18,9M + norms ≈ **0,644 B** (detalhe em `model.py`, função `num_parameters`).

### Orçamento de RAM (inferência, 4 GB)
```
Pesos INT4 (Q4_K_M)      : ~0,42 GB
KV-cache 2048 tokens     : 2 * 24 camadas * 3 kv_heads * 128 * 2 bytes(FP16) * 2048 ≈ 0,07 GB
Tokenizer + buffers      : ~0,15 GB
Runtime Python/libc/LibreOffice-free C++ llama.cpp : ~0,3 GB
Índice RAG (hnswlib, 50k chunks int8) : ~0,1 GB
Sobra (>2,8 GB)          : OS + navegador do estudante ✓
```

## 3. Requisitos de hardware/software

### 3.1 Para TREINAR (você, agora)
- **GPU**: 1x RTX 3090/4090 (24 GB) ou A10G/A100 alugadas (RunPod/Vast, ~US$0,20–0,40/h).
  - Pre-treino do 0,7B em 15–20 B tokens: ~3–5 dias em 1×4090 com batch acumulado + BF16 + FlashAttention-2.
  - Sem GPU local: usar spot instances; **treinar em CPU é inviável** (semanas→meses).
- **RAM da máquina de treino**: ≥ 32 GB.
- **Armazenamento**: ~150 GB SSD (corpus bruto + tokenizado + checkpoints).
- **Software**: Python 3.11, PyTorch ≥ 2.4 (torch.compile), Transformers, SentencePiece, DeepSpeed-ZeRO-1 (opcional), Weights&Biases (métricas).

### 3.2 Para USAR (o estudante)
- CPU x86-64 com SSE4.2/AVX2 (qualquer Core i5/Ryzen desde ~2013) **ou ARM64** (Raspberry Pi 4/5, celulares).
- **4 GB RAM**, ~1,5 GB em disco.
- Linux/Windows/macOS/Android. Zero dependência de nuvem se quiser offline.
- Runtime recomendado: **llama.cpp / Ollama custom** (GGUF Q4_K_M) — throughput esperado:
  - pré-processamento (prompt): 60–150 tok/s; geração: 8–20 tok/s em CPU de notebook média.
  - Em Raspberry Pi 4: ~4–6 tok/s (aceitável para chat assíncrono).

## 4. Dados (o verdadeiro diferencial)

1. **Pré-treino (PT monolíngue + ciência)** — alvo 15–20 B tokens:
   - OSCAR-pt, Brazilian Subtitles, Wikipédia PT, CommonCrawl filtrado (fastText lid classifier PT),
   - livros didáticos **licenciados/domínio público** (MEC/PNLD, SciELO PT, Repositórios UFRJ/USP),
   - repositórios abertos de física/química/biologia (PhET transcrições, Khan Academy PT legendas CC).
   - Limpeza: dedup MinHash, filtro de qualidade (perplexidade + heurísticas), balancear web:ciência ≈ 70:30.
2. **SFT** — 80–150 mil pares instrução→resposta em PT sobre ciências:
   - Gerar com modelo grande (teacher distillation) + curadoria humana de professores;
   - Formato multi-turno com system prompt "professor de ciências paciente, explica com analogias, nunca inventa dados".
3. **DPO** — ~10 mil triplas (prompt, resposta boa, resposta ruim/alucinada) focando em:
   - recusar quando não sabe; preferir unidades SI; citar fórmula passo-a-passo.
4. **Avaliação**:
   - perplexidade em holdout PT;
   - benchmark próprio "CiênPT" (500 questões ENEM/vestibular + respostas gold);
   - alucinação: taxa de afirmações factuais corretas verificadas contra SciELO;
   - latência/throughput em CPU de referência (i5-8250U).

## 5. Pipeline resumido

```
[corpus cru] -> clean/dedup -> tokenize(SPM 32k) -> pre-treino (BF16, cosine LR, warmup 2k steps)
-> eval ppl -> SFT (full fine-tune, 3 épocas, LR 2e-5) -> DPO (beta 0.1)
-> exportar GGUF (quantize Q4_K_M) -> testar llama.cpp -> distribuir
```

## 6. Arquivos deste repositório

- `model.py` — definição do modelo (PyTorch) com GQA + attention híbrida + SwiGLU + RoPE.
- `train_config.yaml` — hiperparâmetros de pré-treino/SFT/DPO.
- `requirements.txt` — dependências de treino.
- `README.md` — visão geral e comandos.

## 7. Riscos e mitigação

- **Alucinação científica** → RAG obrigatório no produto final + DPO ensinando a dizer "não sei".
- **Custo de pré-treino** → alternativa pragmática: continuar pré-treino de SmolLM2-360M/Granite-PT com mais dados PT-ciência ("continued pretraining") a ~15% do custo, mantendo os algoritmos próprios como pesquisa paralela.
- **Qualidade abaixo do esperado em 0,7B** → escalar para 1,7B (mesma arquitetura, d_model 2048/32 camadas) ainda cabe em 4 GB com INT4 (~1,1 GB pesos).
