# GPU-LLM-011 — Relatório F0: Microbenchmark de Device-Side Enqueue

> **Status:** GATE F0 = PASS (Validado no Hardware Físico)
> **Data de Execução:** 2026-11-28T13:06:18-03:00
> **Dispositivo:** gfx1032 (OpenCL 2.0 AMD-APP (3652.0))
> **Driver:** 3652.0 (PAL,LC)
> **OpenCL C:** OpenCL C 2.0

## 1. Sumário Executivo
A Fase F0 teve como objetivo demonstrar inequivocamente se o driver AMD Radeon RX 6600 (RDNA2 `gfx1032`) suporta a criação de filas no dispositivo (`CL_QUEUE_ON_DEVICE`) e a execução autônoma de despachos GPU-to-GPU (`enqueue_kernel`) em OpenCL C 2.0 sem regressão ou contato com a Fase E6 (congelada).

**Resultado:** O compilador OpenCL C 2.0 (`-cl-std=CL2.0`) e o runtime executaram com sucesso todas as cadeias pai-filho propostas, incluindo dependências explícitas por eventos e cadeias de até 16 filhos, com código de retorno `CLK_SUCCESS` (0) e verificação matemática de sentinelas na VRAM.

## 2. Capacidades de Fila On-Device (F0.1)
| Propriedade OpenCL 2.0 | Valor Obtido |
|---|---|
| `CL_DEVICE_MAX_ON_DEVICE_QUEUES` | 1 |
| `CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE` | 8388608 bytes (8 MB) |
| `CL_DEVICE_QUEUE_ON_DEVICE_PREFERRED_SIZE` | 262144 bytes (256 KB) |
| `CL_DEVICE_MAX_ON_DEVICE_EVENTS` | 1024 |
| `CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES` | 0x00000003 |
| `CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES` | 0xFF000000 |

## 3. Resultados dos Cenários de Teste (F0.2 - F0.4)
| Cenário | Operação | Status `enqueue_kernel` | Resultado Matemático VRAM | Veredito |
|---|---|---|---|---|
| **Cenário 1** | 1 Filho (16 work-items) | `0` (CLK_SUCCESS) | 136 (Esperado: 136) | **PASS** |
| **Cenário 2** | 2 Filhos encadeados com `clk_event_t` | `0` / `0` | Out0: 1360 / Out1: 2720 | **PASS** |
| **Cenário 3** | Cadeia de 8 filhos | `0` em todos (8/8) | Somatórios sentinela corretos | **PASS** |
| **Cenário 4** | Cadeia de 16 filhos | `0` em todos (16/16) | Somatórios sentinela corretos | **PASS** |

## 4. Hashes Criptográficos SHA-256 dos Artefatos de F0
| Arquivo | SHA-256 |
|---|---|
| `GPU-LLM-011/kernels/f0_parent_child.cl` | `EE195ACFDA644E90499EB353098827CC873927AAA354145341A533E57AF5FA37` |
| `GPU-LLM-011/tests/opencl_f_wrapper.nim` | `76750CC7486E2D422D2A45C7AEDF8FDBCE87D8AC49DDEF8B42FAD12773776099` |
| `GPU-LLM-011/tests/test_f0_capabilities.nim` | `C962F1D6DC4EFBFF4C77D20F56A7E2717587CBF9162E30610FD205A2CF9A9FB6` |
| `GPU-LLM-011/tests/test_f0_device_enqueue.nim` | `85DB7A44F0D6927E058FDAF10BF3DA2540A89137542D46C4AC284F29160E0687` |
| `GPU-LLM-011/metrics/f0_capabilities.json` | `EEA894F6A0D1528C6CA8D0E710AF01E867DBAEC460D35722DCF59E9BF3084F06` |
| `GPU-LLM-011/metrics/f0_device_enqueue_metrics.json` | `27920501CDA5B7C0D9A01D7D2D14EFDB68D6189E7B63B838D1275C53D8E217BC` |

## 5. Conclusão e Próximo Passo (Gate F0 -> F1)
O hardware e o driver suportam nativamente e de forma robusta o Device-Side Enqueue em OpenCL C 2.0. Com a conclusão de F0 com **PASS TOTAL**, a fase experimental está apta a prosseguir para o **F1: Protótipo de Máquina de Estados Autoregressiva Resident na GPU** sem interferência na Fase E6 congelada.
