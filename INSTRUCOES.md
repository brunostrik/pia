# LUSITANA — Assistente de Ciências offline (Windows · Linux · macOS)

IA generativa local para estudantes de ciências, em português. Depois de
instalada, **funciona totalmente isolada da internet**: nenhum componente faz
requisições externas em tempo de uso (modo offline forçado por variáveis de
ambiente + caminhos locais).

## Como funciona (resumo)
- **Base pronta**: Qwen2.5-1.5B-Instruct (Apache-2.0), quantizada GGUF Q4_K_M
  (~1,1 GB) rodando em CPU via llama.cpp — sem GPU, com 4 GB de RAM bastam.
- **RAG científico local**: seus arquivos .txt/.md em `app/data/corpus/` são
  indexados com embeddings multilingual-e5-small; cada resposta cita as fontes.
- **Persona pedagógica**: prompt de sistema socrático, respostas sempre em PT-BR.
- **Duas interfaces**: terminal (`app/interface.py`) e web local opcional
  (`app/web.py`, só em 127.0.0.1).

## Estrutura
```
app/config.py            # hiperparâmetros (threads, contexto, persona, RAG)
app/engine.py            # inferência local (GGUF ou PyTorch)
app/retriever.py         # índice vetorial próprio, sem FAISS
app/chat.py              # RAG + LLM + histórico
app/interface.py         # chat no terminal (padrão)
app/web.py               # chat no navegador (opcional, localhost)
app/data/corpus/         # >>> coloque aqui seu material didático (.txt/.md) <<<
scripts/setup_offline.py # download/indexação/pacote (exige internet 1x)
scripts/iniciar.bat      # atalho Windows   scripts/iniciar.sh  Linux/macOS
requirements-app.txt     # dependências Python
models/                  # pesos (criada pelo setup; não vai ao Git)
```

---

# PARTE 1 — Preparar o pacote (PC COM internet, ~20 min)

Você precisa de internet **uma única vez**, para baixar os pesos e gerar o
pacote que será copiado às máquinas dos alunos.

## 1.1 Windows
1. Instale Python 3.10+ (https://python.org, marque "Add python.exe to PATH").
2. Num terminal (PowerShell), na pasta do projeto:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   pip install --upgrade pip
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements-app.txt
   # llama-cpp-python tem roda pré-compilada p/ Windows:
   pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
   ```
3. Baixe os modelos e indexe o corpus de exemplo:
   ```powershell
   python scripts/setup_offline.py --baixar
   ```

## 1.2 Linux (Ubuntu/Debian)
```bash
sudo apt update && sudo apt install -y python3-venv python3-dev build-essential cmake
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt
CMAKE_ARGS="-DGGML_NATIVE=off" pip install llama-cpp-python   # binário portátil
python scripts/setup_offline.py --baixar
```

## 1.3 macOS (Apple Silicon ou Intel)
```bash
brew install python cmake
python3 -m venv .venv && source .venv/bin/activate
pip install torch
pip install -r requirements-app.txt
pip install llama-cpp-python        # compila com clang; leva ~5 min
python scripts/setup_offline.py --baixar
```

## 1.4 Seu material didático (recomendado)
- Copie apostilas/resumos em `.txt` ou `.md` para `app/data/corpus/`
  (um arquivo por assunto; o nome do arquivo vira a "fonte" citada).
- Reindexe: `python scripts/setup_offline.py --indexar`

## 1.5 Gerar o pacote autocontido para transferir
```bash
python scripts/setup_offline.py --pacote ../lusitana-pacote
```
Resultado: uma pasta (~2 GB) com código + pesos + índice, pronta para
pendrive/rede. Se quiser incluir também o fallback PyTorch (mais pesado,
~5 GB), adicione `--pytorch` antes.

> **Alternativa sem llama.cpp** (evita compilador): em vez de `--baixar` com
> GGUF, use `python scripts/setup_offline.py --baixar --pytorch`. O app passa a
> usar o backend PyTorch automaticamente. Custo: ~3,2 GB de RAM (ainda cabe em
> 4 GB, mas com menos folga) e respostas mais lentas.

---

# PARTE 2 — Instalar na máquina do aluno (SEM internet)

Requisitos do alvo: CPU x86-64 com AVX2 (qualquer processador de ~2013 pra cá)
ou Apple Silicon; **4 GB de RAM**; 3 GB livres em disco. GPU não é usada nem
necessária.

1. Copie a pasta `lusitana-pacote` (pendrive, rede local etc.).
2. Instale **offline** as dependências Python. Na máquina com internet, ANTES
   de gerar o pacote, você pode baixar as wheels:
   ```bash
   pip download -r requirements-app.txt -d wheels/ --only-binary=:all: \
       --platform win_amd64 --python-version 311        # ajuste p/ alvo
   ```
   (para Linux/macOS alvo basta `pip download -r requirements-app.txt -d wheels/`)
   Aí, na máquina isolada:
   ```bash
   python -m venv .venv && source .venv/bin/activate    # Windows: .vens\Scripts\activate
   pip install --no-index --find-links wheels/ -r requirements-app.txt
   ```
   > Dica: se a máquina-alvo for igual à de preparo, simplesmente copie a
   > pasta `.venv`? Não — venv não é portável entre máquinas. Use `wheels/`.
3. Teste a prontidão:
   ```bash
   python scripts/setup_offline.py --verificar
   ```
   Deve mostrar `[OK] LLM GGUF`, `[OK] Embeddings`, `[OK] Índice RAG`.

## Provar que está isolada (opcional, recomendado)
Desligue o Wi-Fi/cabo ou bloqueie o firewall para o executável do Python e rode
o chat normalmente. As variáveis `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1`
(exportadas pelos lançadores) fazem qualquer tentativa residual de rede falhar
na hora, em vez de silenciosamente baixar algo.

---

# PARTE 3 — Usar o chat

| Sistema | Comando |
|---|---|
| Windows | duplo clique em `scripts\iniciar.bat` (ou `python app\interface.py`) |
| Linux | `./scripts/iniciar.sh` (ou `python3 app/interface.py`) |
| macOS | `./scripts/iniciar.sh` (se der permissão: `chmod +x scripts/iniciar.sh`) |

No chat: digite a pergunta e Enter. Comandos: `/ajuda`, `/fontes` (mostra o que
o RAG usou), `/limpar` (nova conversa), `/sair`.

Interface web (opcional): `python app/web.py` → abre `http://127.0.0.1:7860`
no navegador local. Nada é exposto à rede (porta só em localhost, `share=False`).

Velocidade esperada: 5–15 tokens/s em CPU moderna; primeira resposta inclui o
carregamento do modelo (~10–30 s).

---

# Solução de problemas
| Sintoma | Causa provável | Correção |
|---|---|---|
| `Nenhum backend local disponível` | falta `models/*.gguf` | refazer Parte 1.3/2.1 e copiar `models/` |
| Erro ao `pip install llama-cpp-python` | sem compilador C | use o índice de rodas pré-compiladas (1.1) ou mude p/ fallback `--pytorch` |
| Lentidão excessiva | pouca RAM / muitas threads | em `app/config.py` reduza `N_CTX` p/ 2048 e `TOP_K` p/ 3 |
| Respostas sem fonte | corpus vazio/não indexado | coloque .txt em `app/data/corpus/` e rode `--indexar` |
| Trava em 4 GB RAM | outros apps abertos | feche navegador; use GGUF (não PyTorch); `MAX_TOKENS_REPLY=384` |
| Windows SmartScreen no .bat | arquivo não assinado | botão "Executar assim mesmo" (normal p/ script local) |

# Licenças
- Qwen2.5-1.5B-Instruct: Apache-2.0 (uso comercial ok, fine-tuning ok).
- multilingual-e5-small: MIT.
- llama.cpp / llama-cpp-python: MIT.
- Wikipédia/Khan Academy quando usadas no corpus: CC BY-SA — mantenha atribuição.
