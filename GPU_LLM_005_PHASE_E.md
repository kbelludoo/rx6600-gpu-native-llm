# GPU-LLM-005 — Fase E: Particionamento Multi-Workgroup e Sincronização por Fases

## 1. Resumo Executivo e Status das Etapas

A Fase E investiga o particionamento de operadores do Transformer na GPU AMD Radeon RX 6600 (RDNA2 `gfx1032`, OpenCL 2.0), utilizando **sincronização por fronteiras de despacho** na fila de comandos da GPU para permitir múltiplos workgroups simultâneos sem spinlocks globais e sem leituras intermediárias de ativações ou tokens pela CPU.

### Status de Validação:
- **E0 (Concorrência de Workgroups)**: Executado. Demonstra concorrência no silício com tempo estável de 1 a 14 workgroups. Conforme apontado na auditoria, a telemetria não rastreia o mapeamento físico exato de cada grupo para um WGP específico (o que requer profiling de baixo nível via AMD RGP).
- **E1 (MatMul Distribuído Q8_0)**: Executado. Aceleração de 7,3x a 11,4x obtida exclusivamente em relação à referência de 1 workgroup da Fase D. Contra a Fase C (que já usava despacho aberto), a Fase E Grid foi ligeiramente mais lenta (28,88 µs vs 23,56 µs em atenção e 58,00 µs vs 48,40 µs em Gate). Paridade bit-exact comprovada no kernel Grid; o kernel Wave LDS apresentou resíduo de ordem de soma de $1,2 \times 10^{-7}$.
- **E2 (Operadores Fundidos QKV e Gate-Up-SwiGLU com Mitigação de VGPRs)**: **Concluído e Aprovado**.
  - Corrigida conversão `half_to_float` para subnormais com expoente com sinal (`int exp`).
  - Corrigido streaming de pesos com sincronização explícita (`clFinish`).
  - Comparação direta executada contra os kernels originais de `kernels/tinyllama_phase_c.cl` e `kernels/tinyllama_phase_d_megakernel.cl` (100% preservados).
  - No operador **Gate-Up-SwiGLU Fused**, a Fase E2 reduziu a pressão de registradores (VGPRs) através de reúso sequencial, atingindo **91,48 µs contra 183,76 µs da Fase C Original** (**aceleração de 2,01x no silício** e superação do defeito DEF-001).
  - Paridade numérica: **0.00000000 de diferença absoluta (bit-exact)** em Q, K, V e FFN_Act.

---

## 2. Investigação E0: Telemetria de Concorrência

Executada via [[test_e0_cu_occupancy.nim](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/test_e0_cu_occupancy.nim)] medindo latência de evento OpenCL (`clGetEventProfilingInfo`):

| Workgroups (WG) | Global Work Size | Local Work Size | Tempo no Silício (µs) | Throughput Relativo | Eficiência Paralela |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 256 | 256 | 1583,00 µs | 1,00x | 100,0% |
| **2** | 512 | 256 | 1585,40 µs | 2,00x | 99,8% |
| **4** | 1024 | 256 | 1584,48 µs | 4,00x | 99,9% |
| **7** | 1792 | 256 | 1585,40 µs | 6,99x | 99,8% |
| **14** | 3584 | 256 | **1590,92 µs** | **13,93x** | **99,5%** |
| **28** | 7168 | 256 | 2450,84 µs | 18,09x | 64,6% |
| **56** | 14336 | 256 | 4931,52 µs | 17,98x | 32,1% |

*Ressalva Técnica*: A estabilidade temporal de 1 a 14 workgroups é evidência reproduzível de capacidade concorrente de execução, mas não identifica a posição física de cada workgroup no silício nem constitui prova formal de que cada workgroup ocupou um WGP independente.

---

## 3. Investigação E1: MatMul Q8_0 Distribuído

Executada via [[test_e1_distributed_matmul.nim](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/test_e1_distributed_matmul.nim)] sobre tensores da camada 0 do TinyLlama-1.1B Q8_0:

| Tensor e Dimensão | Fase D (1 WG Ref) | Fase C (Original OpenCL) | Fase E Grid-Stride | Fase E Wave LDS | Paridade Numérica |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `attn_output` ($2048 \times 2048$) | 212,04 µs | **23,56 µs** | 28,88 µs | 26,56 µs | Grid: **0.00000000**<br>Wave LDS: $1,2 \times 10^{-7}$ |
| `ffn_gate` ($5632 \times 2048$) | 550,28 µs | **48,40 µs** | 58,00 µs | 65,08 µs | Grid: **0.00000000**<br>Wave LDS: $4,8 \times 10^{-7}$ |

*Conclusão Técnica*: O particionamento multi-workgroup da Fase E supera amplamente a referência serial da Fase D (7,3x a 11,4x), mas o despacho da Fase C com dimensionamento automático do driver foi ligeiramente mais rápido em matrizes simples isoladas.

---

## 4. Investigação E2: Operadores Fundidos QKV e Gate-Up-SwiGLU

### 4.1 Correções Críticas Implementadas
1. **Conversão IEEE 754 Float16 para Subnormais**: O kernel [[kernels/tinyllama_phase_e2.cl](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/kernels/tinyllama_phase_e2.cl)] utiliza expoente inteiro com sinal (`int exp`), validado formalmente em [[test_e2_fused_operators.nim](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/test_e2_fused_operators.nim)] contra subnormais extremos (`0x0001` resultando em $5,960464 \times 10^{-8}$ e `0x03FF` em $6,097555 \times 10^{-5}$).
2. **Streaming Sincronizado**: O upload DMA de 1.116 MB para VRAM emprega verificação de status a cada bloco e chamada explícita de `clFinish(queue)` antes de qualquer invocação.
3. **Redução de Pressão de VGPR no Gate-Up-SwiGLU**: Na Fase C, o kernel fundido C2 sofria degradação (190 µs) por acumular dois produtos escalares de 64 blocos simultaneamente no mesmo contexto de registradores. Na Fase E2 (`k_fused_gate_up_swiglu_e2_exact`), o cálculo do Gate e sua ativação SwiGLU ocorrem primeiro, liberando registradores antes do cálculo do Up, dobrando a ocupação de wavefronts.

### 4.2 Resultados Experimentais (30 Repetições com Mediana, Mín, Máx e Desvio Padrão)

#### Teste E2.1: QKV Fused MatMul ($2560 \times 2048$, 5,57 MB)
| Implementação | Configuração de Workgroups | Mediana (µs) | Mínimo (µs) | Máximo (µs) | Desvio Padrão (µs) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Fase C Original** | 2560 th (Local nil) | **24,40 µs** | 23,04 µs | 83,68 µs | 13,91 µs |
| **Fase E2 Exact (10 WG)** | 10 WG x 256 th | 30,88 µs | 29,96 µs | 99,92 µs | 12,40 µs |
| **Fase E2 Exact (20 WG)** | 20 WG x 128 th | 29,48 µs | 28,44 µs | 103,84 µs | 13,37 µs |
| **Fase E2 Exact (40 WG)** | 40 WG x 64 th | 29,60 µs | 28,68 µs | 31,12 µs | 0,58 µs |
| **Fase E2 Grid (14 WG)** | 14 WG x 256 th | 31,16 µs | 30,32 µs | 36,92 µs | 1,13 µs |
| **Fase E2 Grid (28 WG)** | 28 WG x 128 th | **29,12 µs** | 28,72 µs | **30,00 µs** | **0,27 µs** |

- **Paridade Numérica**:
  - Buffer Q (2048 elementos): **Max Diff = 0.00000000**, Mean Diff = 0.00000000
  - Buffer K (256 elementos): **Max Diff = 0.00000000**, Mean Diff = 0.00000000
  - Buffer V (256 elementos): **Max Diff = 0.00000000**, Mean Diff = 0.00000000

#### Teste E2.2: Gate-Up-SwiGLU Fused MatMul ($5632 \times 2048$, 24,5 MB)
| Implementação | Configuração de Workgroups | Mediana (µs) | Mínimo (µs) | Máximo (µs) | Desvio Padrão (µs) | Speedup vs Fase C |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fase C Original** | 5632 th (Local nil) | 183,76 µs | 168,40 µs | 559,00 µs | 74,34 µs | 1,00x (Ref) |
| **Fase E2 Exact (22 WG)** | 22 WG x 256 th | **91,48 µs** | **87,40 µs** | **136,48 µs** | **12,42 µs** | **2,01x mais rápido** |
| **Fase E2 Exact (44 WG)** | 44 WG x 128 th | 122,08 µs | 105,32 µs | 468,16 µs | 65,88 µs | 1,51x |
| **Fase E2 Exact (88 WG)** | 88 WG x 64 th | 120,68 µs | 104,32 µs | 146,04 µs | 7,57 µs | 1,52x |
| **Fase E2 Grid (14 WG)** | 14 WG x 256 th | 164,36 µs | 160,68 µs | 900,12 µs | 144,29 µs | 1,12x |
| **Fase E2 Grid (28 WG)** | 28 WG x 128 th | 155,72 µs | 152,00 µs | 209,40 µs | 9,85 µs | 1,18x |

- **Paridade Numérica**:
  - Buffer FFN_Act (5632 elementos): **Max Diff = 0.00000000**, Mean Diff = 0.00000000
  - 0 valores `NaN`, 0 valores `Inf`.

---

## 5. Tabela de Hashes SHA-256 dos Artefatos

Todos os arquivos originais das Fases C e D foram rigorosamente preservados inalterados:

| Arquivo | Hash SHA-256 | Papel no Projeto |
| :--- | :--- | :--- |
| `kernels/tinyllama_phase_c.cl` | `CB0B7BF3756C4A4B03E9536A9865D77EF4E132785E75D62DAC1828AC3CD95390` | Original Preservado (Referência Fase C) |
| `kernels/tinyllama_phase_d_megakernel.cl` | `62F39520F8F4250E27E19E06F848C60B2E0F4BDABFE2E6D27F765DC45D5F6C44` | Original Preservado (Referência Fase D) |
| `kernels/tinyllama_phase_e2.cl` | `66F391CE652BC3C9655A76425A1BA0B1D6C85E5E5D18DE1EC31716C2C0758FF2` | Novo Kernel Fase E2 |
| `test_e2_fused_operators.nim` | `964B6DBF47014D2552C3BF81858D39FBBDBB8C2EBCF5184504F756C488268B3D` | Harness de Validação e Benchmark |
