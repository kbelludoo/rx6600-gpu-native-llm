# GPU-LLM-001 — Auditoria do Motor de IA Residente na GPU

**Data:** 28 de Novembro de 2026  
**Hardware Alvo:** AMD Radeon RX 6600 (RDNA2 `gfx1032`, 28 Compute Units, 8 GB GDDR6)  
**Ambiente de Software:** Windows x86_64, Driver AMD OpenCL 2.0, Compilador Nim 2.2.12 (`--mm:orc`)  
**Escopo da Auditoria:** `src/tinyllama_parallel_runner.nim`, `src/gpu_runtime.nim`, `src/gguf_reader.nim`, `src/tokenizer.nim` e Kernels OpenCL associados.

---

## 1. Arquitetura Atual

A base de código atual possui **três implementações distintas** de execução de LLM na GPU, com níveis de maturidade e propósitos muito diferentes:

1. **TinyLlama-1.1B Runner (`src/tinyllama_parallel_runner.nim` + `kernels/tinyllama_engine.cl` / `kernels/tinyllama_parallel.cl`):**
   - Modelo real em quantização Q8_0 (1.17 GB, 22 camadas Transformer, dimensão 2048, 32 cabeças Q, 4 cabeças KV, vocabulário 32.000).
   - O modelo de 1.17 GB é transferido via DMA para a VRAM (`weightsVramBuf`).
   - Os pesos permanecem residentes na VRAM, assim como os tensores de ativação intermediários e o buffer de KV-cache.
   - **Estrutura de Execução:** O pipeline é decomposto em múltiplos kernels OpenCL especializados (`k_embed_token`, `k_rmsnorm`, `k_matmul_q8`, `k_rope`, `k_gqa_attention`, `k_residual_add`, `k_swiglu`, `k_sample_argmax`).
   - O controle do laço de inferência reside **100% no host (CPU)**.

2. **Autonomous GPU-LLM Runtime (`src/gpu_runtime.nim` + `kernels/transformer_engine.cl`):**
   - Protótipo conceitual de "Megakernel Soberano" (`run_autonomous_gpu_llm`).
   - Modelo **brinquedo** (*toy model*): 1 única camada, dimensão 64, vocabulário 64, 4 cabeças de dimensão 16.
   - Execução restrita à thread 0 (`if (get_global_id(0) != 0) return;`).
   - Não suporta modelos reais nem formatos quantizados (Q8_0, Q2_K, I2_S).

3. **Falcon3-7B e Gemma Runners (`src/falcon3_7b_real_runner.nim`, `src/gemma_wave32_runner.nim`):**
   - Executores reais para modelos maiores (Falcon3 7B em I2_S com 28 camadas e Gemma 4 E2B em Q2_K com 35 camadas).
   - Seguem o mesmo padrão arquitetural do TinyLlama: tensores na VRAM, mas loop autoregressivo e despacho de kernels controlados pela CPU.

---

## 2. Fluxo Real de Execução

### Fase 1: Inicialização e Carregamento (Host / CPU)
1. Leitura de metadados GGUF via `inspectLlamaGguf` no arquivo local.
2. Extração da tabela de tensores (offsets, dimensões e tipos).
3. Inicialização da plataforma OpenCL e seleção do dispositivo GPU (`gfx1032`).
4. Criação do contexto OpenCL e da fila com profiling ativado (`CL_QUEUE_PROFILING_ENABLE`).
5. Compilação dos shaders OpenCL C a partir do arquivo `.cl`.
6. Alocação dos buffers de ativação, KV-Cache e saída na VRAM.
7. Alocação do buffer contínuo de pesos (`weightsVramBuf`) na VRAM (1.17 GB).
8. Upload via streaming DMA da CPU para a GPU em blocos de 64 MB (`clEnqueueWriteBuffer`).
9. Mapeamento dos offsets de cada uma das 22 camadas do modelo na VRAM.

### Fase 2: Prefill do Prompt (Híbrido: Controle CPU, Cálculo GPU)
1. Tokenização do prompt de texto na CPU via busca gulosa de substrings em `tokenMap`.
2. Para cada token do prompt:
   - Host despacha `k_embed_token` para extrair vetor de 2048 floats do embedding Q8_0.
   - Host itera por 22 camadas. Em cada camada, submete sequencialmente:
     - `k_rmsnorm` (Attention RMSNorm)
     - `k_matmul_q8` (Q: 2048 × 2048)
     - `k_matmul_q8` (K: 256 × 2048)
     - `k_matmul_q8` (V: 256 × 2048)
     - `k_rope` (RoPE e escrita no KV-Cache)
     - `k_gqa_attention` (Atenção sobre histórico de posições passadas)
     - `k_matmul_q8` (Projeção de Saída da Atenção: 2048 × 2048)
     - `k_residual_add` (Adição residual no vetor de ativação)
     - `k_rmsnorm` (FFN RMSNorm)
     - `k_matmul_q8` (FFN Gate: 5632 × 2048)
     - `k_matmul_q8` (FFN Up: 5632 × 2048)
     - `k_swiglu` (Ativação SwiGLU: SiLU(Gate) * Up)
     - `k_matmul_q8` (FFN Down: 2048 × 5632)
     - `k_residual_add` (Adição residual no vetor de ativação)
   - Incremento de `currentPos` na CPU.

### Fase 3: Geração Autoregressiva de Tokens (Gargalo de Sincronização Host-Device)
Para cada token até `maxTokensToGen`:
1. Host despacha `k_rmsnorm` final sobre o estado acumulado `xBuf`.
2. Host despacha `k_matmul_q8` para calcular 32.000 logits (`output.weight`).
3. Host despacha `k_sample_argmax` na GPU sobre os 32.000 logits.
4. **Transferência PCIe Síncrona:** A CPU lê o buffer `bestTokenBuf` via `clEnqueueReadBuffer`.
5. **Barreira de Sincronização:** A CPU bloqueia até a conclusão com `clFinish(queue)`.
6. CPU verifica se o token é EOS (`token == 2`); se sim, encerra o laço.
7. CPU decodifica o token em texto e faz o flush para `stdout`.
8. Host despacha `k_embed_token` para o novo token e reexecuta todas as 22 camadas (11 kernels por camada = 242 dispatches) para computar a ativação do próximo passo.
9. **Total de chamadas de kernel despachadas pela CPU a cada token:** **246 dispatches!**

---

## 3. Matriz CPU versus GPU por Operação

| Operação | Executor Real | Onde Residem os Dados | Descrição / Observações |
| :--- | :---: | :---: | :--- |
| **Parsing GGUF** | **CPU** | RAM do Sistema | Lê cabeçalho, tabelas e strings do arquivo `.gguf`. |
| **Tokenização (Prompt)** | **CPU** | RAM do Sistema | Busca gulosa em tabela hash de strings. |
| **Alocação de VRAM** | **CPU** | Host / Driver | `clCreateBuffer` gerenciado pela API do host. |
| **Upload DMA de Pesos** | **CPU → GPU** | Barramento PCIe | Streaming de 1.17 GB via `clEnqueueWriteBuffer`. |
| **Lookup de Embedding** | **GPU** | VRAM | `k_embed_token` lê Q8_0 e desquantiza para float32. |
| **RMSNorm** | **GPU** | VRAM | `k_rmsnorm` com pesos F32 da camada. |
| **Projeções Lineares (Q, K, V, Out)** | **GPU** | VRAM | `k_matmul_q8` em lotes de linhas. |
| **RoPE (Positional Embed)** | **GPU** | VRAM | `k_rope` aplica rotações nos vetores Q e K. |
| **Atualização do KV-Cache** | **GPU** | VRAM | `k_rope` escreve K e V nas fatias da camada. |
| **Atenção GQA (Softmax)** | **GPU** | VRAM | `k_gqa_attention` calcula scores e produtos com V. |
| **Ativação SwiGLU** | **GPU** | VRAM | `k_swiglu` calcula SiLU(Gate) * Up elemento a elemento. |
| **Projeções FFN (Gate, Up, Down)**| **GPU** | VRAM | `k_matmul_q8` com pesos Q8_0. |
| **Conexões Residuais** | **GPU** | VRAM | `k_residual_add` in-place na VRAM. |
| **Head Logits (32k vocab)** | **GPU** | VRAM | `k_matmul_q8` gera 32.000 logits em F32. |
| **Amostragem (ArgMax)** | **GPU** | VRAM | `k_sample_argmax` varre 32.000 logits e acha o índice. |
| **Leitura do Token Amostrado** | **GPU → CPU** | Barramento PCIe | `clEnqueueReadBuffer` de 4 bytes síncrono. |
| **Barreira Host-Device** | **CPU** | Driver OpenCL | `clFinish(queue)` força CPU a esperar a GPU. |
| **Verificação de Parada (EOS)** | **CPU** | CPU Registradores | `if nextToken == 2: break`. |
| **Detokenização e Impressão** | **CPU** | Console Host | Conversão do token ID em string UTF-8. |
| **Orquestração de Camadas** | **CPU** | CPU Loop | CPU comanda cada um dos 246 dispatches por token. |

---

## 4. Dependências do Host

O motor depende do Host (CPU e Sistema Operacional) para:
1. **Submissão Contínua de Comandos (WDDM Command Stream):** A CPU precisa submeter 246 comandos `clEnqueueNDRangeKernel` a cada token.
2. **Sincronização por Token:** A CPU bloqueia a cada passo aguardando `clFinish`, impedindo a sobreposição de tarefas.
3. **Decisão de Controle de Fluxo:** A verificação de término da sequência (EOS ou contagem máxima) reside no código Nim no host.
4. **Gerenciamento do Ponteiro de Posição:** A variável `currentPos` é incrementada no host e reinjetada como argumento do kernel a cada camada.
5. **Decodificação de Texto:** Não existe gerador de texto ou tokenizer residente na GPU; a conversão de IDs para texto depende inteiramente da CPU.

---

## 5. Problemas Encontrados (Arquivo e Linha)

### Defeitos Críticos (Memory Corruption & Bugs Matemáticos)

1. **[CRÍTICO] Inconsistência Dimensional e Transbordo de KV-Cache (Buffer Overflow na VRAM):**
   - **Localização:**
     - `kernels/tinyllama_engine.cl`, Linha 11: `#define MAX_CONTEXT 512`
     - `src/tinyllama_parallel_runner.nim`, Linha 140: `let maxContext: int32 = 128`
     - `src/tinyllama_parallel_runner.nim`, Linha 155: `let kvCacheBytes = 22 * 2 * maxContext * kvDim * sizeof(float32)`
   - **Mecanismo do Erro:** O host aloca espaço para apenas 128 posições (`22 * 2 * 128 * 256 * 4 = 5.76 MB`). Contudo, o kernel calcula o offset da camada usando `MAX_CONTEXT = 512`:
     $$\text{layer\_k\_base} = \text{layer\_idx} \times 2 \times 512 \times 256 \times 4$$
     Na camada 6, o offset atinge $6.29\text{ MB}$, ultrapassando o buffer total de $5.76\text{ MB}$. Da camada 6 à 21, as leituras e gravações de K e V ocorrem fora dos limites alocados, corrompendo a memória de ativação e gerando tokens desconexos (*gibberish*).

2. **[CRÍTICO] Bug de Underflow em Inteiro Sem Sinal na Desquantização Half:**
   - **Localização:** `kernels/tinyllama_engine.cl`, Linhas 13–27 (`half_to_float`)
   - **Mecanismo do Erro:**
     ```c
     uint exp = ((uint)h & 0x7C00u) >> 10;
     if (exp == 0) {
         if (mant == 0) return as_float(sign);
         while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
     ...
     ```
     A variável `uint exp` é um inteiro de 32 bits sem sinal. Quando `exp == 0` e o valor é subnormal, a instrução `exp--` gera um *underflow* para `0xFFFFFFFF` (4.294.967.295). As operações subsequentes (`exp + (127 - 15)` e `exp << 23`) corrompem o expoente IEEE-754 do float, produzindo NaN ou magnitudes errôneas em tensores quantizados.

3. **[MÉDIO] Subutilização Massiva dos Compute Units da RX 6600 na Atenção:**
   - **Localização:**
     - `src/tinyllama_parallel_runner.nim`, Linha 283: `var gRope: csize_t = 32`
     - `kernels/tinyllama_engine.cl`, Linha 174: `int hq = get_global_id(0); if (hq >= NUM_HEADS) return;`
   - **Mecanismo:** O kernel de atenção GQA e o RoPE são disparados com `global_work_size = 32`. Isso aloca apenas **1 única Wavefront (32 threads)** na GPU. Como a RX 6600 possui 28 Compute Units (896 Wavefronts concorrentes possíveis), **27 Compute Units ficam 100% ociosas** durante o cálculo de atenção de todas as camadas.

4. **[MÉDIO] Ineficiência Algorítmica no RMSNorm (Sem Redução Paralela):**
   - **Localização:** `kernels/tinyllama_engine.cl`, Linhas 66–70
   - **Mecanismo:** Cada uma das 2048 threads calcula sequencialmente a soma dos quadrados de todos os 2048 elementos do vetor (`for (int i = 0; i < dim; i++) sum_sq += in[i] * in[i];`). Não há redução paralela com memória local (`__local`) ou primitivas de subgrupo, gerando 2048 execuções idênticas e redundantes do mesmo laço.

5. **[MÉDIO] Amostragem ArgMax em Thread Única Sequencial:**
   - **Localização:** `kernels/tinyllama_engine.cl`, Linha 299: `if (get_global_id(0) != 0) return;`
   - **Mecanismo:** Apenas a thread 0 executa a busca do maior logit em um loop linear de 32.000 iterações na GPU.

6. **[BAIXO] Tokenizer Simplificado e Ausência de Suporte BPE:**
   - **Localização:**
     - `src/tokenizer.nim`: Contém vocabulário estático de 80 palavras em português, incompatível com o vocabulário de 32.000 tokens do LLaMA.
     - `src/tinyllama_parallel_runner.nim`, Linhas 26–52: Implementa casamento guloso de substrings (*greedy substring match*), que não obedece à hierarquia de merges do Byte-Pair Encoding (BPE), quebrando prompts que contêm palavras raras ou pontuação composta.

7. **[BAIXO] GGUF Reader Incompleto para Outras Arquiteturas:**
   - **Localização:** `src/gguf_reader.nim`, Linhas 93–99
   - **Mecanismo:** Filtra apenas chaves com prefixo `"llama."`. Chaves de modelos como `"falcon."` e `"gemma."` são ignoradas, exigindo que os executores dessas redes definam constantes estáticas no código.

---

## 6. Testes Executados e Resultados Brutos

Os seguintes testes físicos e não-destrutivos foram executados na AMD Radeon RX 6600:

### Teste 1: Execução do TinyLlama-1.1B Q8_0 no Silício
- **Comando:** `.\src\tinyllama_parallel_runner.exe "Hi" 3`
- **Resultados Brutos:**
  - VRAM Alocada para Pesos: 1.116,54 MB (1.170.781.568 bytes)
  - Taxa de Streaming DMA Inicial: 1.634,7 MB/s (tempo de upload: 0,68 s)
  - Prompt: `"Hi"` $\rightarrow$ Tokens: `@[1, 6324]`
  - Tokens Gerados: 3 tokens
  - Tempo Médio por Token: **127,61 ms** (Taxa: **7,84 tokens/s**)
  - Utilização da CPU: 0.0% de processamento matemático, mas **100% de dependência para despacho**.
  - Saída Bruta: `Hi stateInstancedist` (evidenciando a corrupção de contexto decorrente do bug de `MAX_CONTEXT` e `half_to_float`).

### Teste 2: Benchmark de Precisão Numérica e Throughput por Quantização
- **Comando:** `.\benchmark_precision_comparison.exe`
- **Condições:** Matriz 2048 × 2048 (4.194.304 pesos) com distribuição normal $\mathcal{N}(0, 0.04^2)$ na RX 6600.
- **Resultados Brutos Medidos por Profiling OpenCL:**
  - **FP32:** 16,00 MB | 964,24 µs | 17,41 GB/s | MSE: 0,000000 | Cosine Sim: 1,0000 | Speedup: 1,0x
  - **1-Bit (Sign 64-bit):** 0,75 MB | 26,90 µs | 29,23 GB/s | MSE: 0,393973 | Cosine Sim: 0,7973 | Speedup: 35,8x
  - **1.58-Bit (I2_S Ternário):** 1,50 MB | 64,02 µs | 24,57 GB/s | MSE: 0,283108 | Cosine Sim: 0,9071 | Speedup: 15,1x
  - **2-Bit (4 Níveis 64-bit):** 1,50 MB | 42,51 µs | 37,00 GB/s | MSE: 0,229499 | Cosine Sim: 0,9085 | Speedup: 22,7x
  - **8-Bit (Q8_0 int8):** 4,50 MB | 195,21 µs | 24,17 GB/s | MSE: 0,000031 | Cosine Sim: 1,0000 | Speedup: 4,9x

### Teste 3: Autonomia com Ring Buffer e 0% de CPU
- **Comando:** `.\test_gpu_os_sovereign_autonomy.exe`
- **Resultados Brutos:**
  - Chamadas de Kernel da CPU: **1** (apenas o handoff inicial).
  - Operações Autônomas Concluídas na VRAM: **116 operações** (29 projeções neurais I2_S, 29 buscas vetoriais, 29 roteamentos IPC).
  - Tempo Ativo de CPU (`GetProcessTimes` Win32): **0 µs** (0,00% de uso de CPU).
  - Tempo de Silício na GPU: **4,99 ms**.

---

## 7. Hipóteses Ainda Não Verificadas

1. **Hipótese da Fusão de Camada Única (Single-Layer Kernel Fusion):**
   - Não foi verificado se é possível fundir todas as 11 operações de uma camada Transformer (Norm + QKV + RoPE + Attn + OutProj + Norm + GateUp + SwiGLU + DownProj + Residual) em um único kernel sem esgotar a memória local (`LDS` de 64 KB por CU) e os registradores vetoriais (`VGPR`) da RX 6600.
2. **Hipótese do Supervisor Persistente com 100% dos Pesos do TinyLlama:**
   - O teste de persistência autônoma com 0% de CPU foi validado em um microkernel com pesos I2_S e 116 operações. Resta verificar a estabilidade do driver AMD no Windows sob um loop persistente que processe todas as 22 camadas reais do TinyLlama sem timeouts do subsistema TDR (Timeout Detection and Recovery) do Windows.
3. **Hipótese de Precisão do Falcon3-7B em I2_S Completo:**
   - Embora tensores individuais de 3072 × 3072 tenham sido executados com sucesso em 34,52 µs, a coerência linguística ponta a ponta das 28 camadas do Falcon3-7B em inferência longa ainda não foi avaliada contra um oráculo de referência (ex: llama.cpp FP16).

---

## 8. Proposta Técnica para a Próxima Etapa (Aguardando Aprovação)

Com base no diagnóstico levantado, a evolução do motor de IA residente deve seguir estas ações prioritárias:

1. **Correção Imediata dos Defeitos de Memória e Aritmética:**
   - Harmonizar `MAX_CONTEXT` para valor uniforme (ex: 256 ou 512) em `src/tinyllama_parallel_runner.nim` e nos kernels `.cl`, eliminando o transbordo de VRAM.
   - Substituir a rotina manual `half_to_float` pela primitiva nativa OpenCL `vload_half` ou usar correção de underflow para subnormais.
2. **Redução Drástica do Overhead de Despacho (Host Dispatch Barrier):**
   - Implementar fusão de kernels (*Kernel Fusion*):
     - Fundir MatMul Q, K e V em um único despacho (`k_matmul_qkv_fused`).
     - Fundir Gate, Up e SwiGLU em um único despacho (`k_fused_gate_up_swiglu`).
     - Reduzir os despachos por camada de 11 para 5 (redução de 246 para 114 despachos por token).
3. **Paralelização dos Estágios Subutilizados:**
   - Reescrever o Attention GQA para distribuir o trabalho em múltiplos workgroups (1 workgroup por cabeça Q = 32 workgroups com redução paralela em LDS).
   - Implementar redução paralela em árvore local para o `k_sample_argmax`.
4. **Handoff Autônomo para o GPU-OS:**
   - Integrar o Ring Buffer de comandos em VRAM validado no experimento de autonomia ao laço de geração do TinyLlama, permitindo que a CPU submeta uma sequência de tokens com um único lançamento persistente.
