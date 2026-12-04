# Especificações de Hardware — `hello-specs.cpp` (Vulkan + Inferência Indireta)

Este documento reúne, em formato organizado e didático, as especificações de GPU e CPU obtidas pelo programa [`hello-specs.cpp`](hello-specs.cpp), distinguindo explicitamente:

1. **Vulkan (Direto):** métricas consultadas diretamente nas estruturas oficiais da API Vulkan (Core + extensões).
2. **Inferência Indireta (Vulkan):** métricas medidas experimentalmente dentro do próprio Vulkan via microbenchmarks (`vkCmdCopyBuffer` + `vkCmdWriteTimestamp`) ou inferidas por tabela de assinatura (`vendorID:deviceID`).
3. **Inferência Indireta (Fora do Vulkan):** métricas da CPU e RAM que o Vulkan não expõe, estimadas **sem ler `/proc/cpuinfo`, `sysfs`, `CPUID`, `dmidecode` nem `std::thread::hardware_concurrency()`**, usando apenas microbenchmarks controlados em C++ (cadeia serial de dependência, *Pointer Chasing*, duplo kernel multi-thread, sondagem `SIGILL` + *Roofline* FMA e *STREAM copy*).

---

## 1. GPU — Métricas Diretas via Vulkan + Inferência Indireta

- **Versão da Instância Vulkan:** `1.4.363`
- **Dispositivos Físicos Vulkan Detectados:** `1`

### 1.1. Resumo da GPU (`AMD Radeon Graphics (RADV RENOIR)`)

| Métrica (GPU) | Valor Obtido | Origem / Método |
| :--- | :--- | :--- |
| **Modelo** | `AMD Radeon Graphics (RADV RENOIR)` | **Vulkan (Direto)** — `VkPhysicalDeviceProperties` |
| **Tipo / Fabricante / PCI** | GPU Integrada (iGPU) — AMD (`0x1002:0x164C`), PCI `0000:03:00.0` | **Vulkan (Direto)** — Core + `VK_EXT_pci_bus_info` |
| **API Vulkan / Driver** | Vulkan `1.4.363` \| `radv` (`Mesa 26.3.1-arch3.5`, CTS `1.4.5.3`) | **Vulkan (Direto)** — Core + `VK_KHR_driver_properties` |
| **VRAM (`DEVICE_LOCAL`)** | `3.21 GiB` (`3290 MiB`) — *compartilhada com RAM em iGPU* | **Vulkan (Direto)** — `VkPhysicalDeviceMemoryProperties2` |
| **Velocidade da VRAM** | **`~40.09 GB/s`** *(efetivos em cópia `DEVICE_LOCAL` de 64 MiB)* | **Inferência Indireta (Vulkan)** — `vkCmdCopyBuffer` + `VkQueryPool` (`Timestamp`) |
| **Banda Host ↔ GPU** | **`H→D: 19.11 GB/s`** \| **`D→H: 20.02 GB/s`** | **Inferência Indireta (Vulkan)** — cópia `HOST_VISIBLE` ↔ `DEVICE_LOCAL` |
| **Unidades SIMD / Cores GPU** | Subgroup/Wavefront = `64 lanes`; `7 CUs` ativos × `4 SIMDs/CU` = **`28 unidades SIMD`** (`10 waves/SIMD`, `800 SGPRs`, `256 VGPRs`) | **Vulkan (Direto)** — `SubgroupProperties` + `VK_AMD_shader_core_properties` / `2` |
| **Memória Compartilhada (LDS)** | `64.00 KiB` por Workgroup | **Vulkan (Direto)** — `limits.maxComputeSharedMemorySize` |
| **Energia Máxima (Watts / TDP)** | **APU integrada (CPU+GPU): `~15 W` nominal (`cTDP 10–25 W`)** *(estimativa de catálogo; Watts reais não são mensuráveis sem sensor físico)* | **Inferência Indireta (Fora do Vulkan)** — *Lookup table* pelo PCI ID `0x1002:0x164C` |

---

### 1.2. Heaps de Memória Vulkan (`VK_EXT_memory_budget`)

| Heap | Classificação | Tamanho Total | Orçamento (`Budget`) | Uso Atual (`Usage`) |
| :---: | :--- | :---: | :---: | :---: |
| `#0` | `HOST` (RAM compartilhada acessível à GPU) | `1.61 GiB` (`1645 MiB`) | `1.32 GiB` (`1354 MiB`) | `0 B` |
| `#1` | `DEVICE_LOCAL` (VRAM / GPU-local) | `3.21 GiB` (`3290 MiB`) | `2.65 GiB` (`2709 MiB`) | `0 B` |

---

### 1.3. Filas de Execução e Limites de Compute (Vulkan Direto)

| Propriedade Vulkan | Valor |
| :--- | :--- |
| **Max WorkGroup Invocations / Size (X×Y×Z)** | `1024 threads` \| `1024 × 1024 × 1024` |
| **Timestamp Period (resolução do contador)** | `10.000 ns/tick` |
| **AMD Shader Cores** | `1 SE × 1 SA × 7 CUs` (`7 CUs` ativos) \| `4 SIMDs/CU` \| `10 waves/SIMD` |
| **AMD Registradores por SIMD** | `800 SGPRs` \| `256 VGPRs` |
| **Queue Family #0** (`1 fila`) | `Graphics, Compute, Transfer, Sparse` |
| **Queue Family #1** (`4 filas`) | `Compute, Transfer, Sparse` |
| **Queue Family #2** (`1 fila`) | `VideoDecode` |
| **Queue Family #3** (`1 fila`) | `VideoEncode` |
| **Queue Family #4** (`1 fila`) | `Sparse` |
| **Extensões Vulkan Suportadas** | `230 extensões` |

---

## 2. CPU & Memória RAM — Completadas por Inferência Indireta (Fora do Vulkan)

> **Atenção:** A API Vulkan **não expõe** especificações da CPU hospedeira, velocidade nominal da RAM nem consumo em Watts. Todas as métricas abaixo (exceto a janela de heap `HOST` do Vulkan) foram obtidas **fora do Vulkan por inferência indireta** via microbenchmarks em C++ ou *lookup* pelo PCI ID da iGPU.

| Métrica Solicitada (CPU / RAM) | Valor Estimado | Origem / Técnica de Inferência Indireta (Fora do Vulkan) |
| :--- | :--- | :--- |
| **Modelo / Família da CPU** | **Família AMD Ryzen 5000U** *(ex.: Ryzen 3 5300U / Ryzen 5 5500U / Ryzen 7 5700U)* | **Inferência Indireta (Fora do Vulkan)** — *Lookup* pelo PCI ID da iGPU (`0x1002:0x164C`); o modelo exato exige `CPUID`/SO |
| **RAM Exposta ao Vulkan** | `1.61 GiB` (`1645 MiB`) *(apenas janela `HOST` do driver; RAM física total não é mensurável só via Vulkan/benchmark seguro)* | **Vulkan (Parcial)** — `VkPhysicalDeviceMemoryProperties2` |
| **Velocidade da RAM** | **`~23.94 GB/s` efetivos** *(STREAM copy de 64 MiB em 6 threads)* | **Inferência Indireta (Fora do Vulkan)** — Microbenchmark *STREAM copy* em buffer maior que a L3 |
| **Clock da CPU (GHz)** | **`~3.99 GHz`** *(boost sob carga 1-thread)* | **Inferência Indireta (Fora do Vulkan)** — Cadeia serial dependente de `ADD` inteiro (latência de 1 ciclo) |
| **Cache da CPU e seus Níveis** | **L1d ≈ `32 KiB`** (`1.25 ns`) \| **L2 ≈ `512 KiB`** (`2.82–5.70 ns`) \| **L3 (1 CCX / por thread) ≈ `4 MiB`** (`9.56–24.84 ns`) \| **RAM ≈ `97.3 ns`** | **Inferência Indireta (Fora do Vulkan)** — *Pointer Chasing* (permutação cíclica aleatória de `4 KiB` a `32 MiB`) |
| **Número de Cores da CPU** | **`≈ 6 núcleos físicos` / `≈ 12 threads lógicos (SMT)`** | **Inferência Indireta (Fora do Vulkan)** — Curva de escalabilidade com duplo kernel (SIMD saturado vs. Escalar, `1–16` threads) |
| **Unidades FP SIMD da CPU** | **`AVX2 + FMA` (`256 bits` / `8 × float32`)**; pico 1-núcleo: **`102.1 GFLOP/s`** → **`≈ 2 unidades FMA de 256 bits por núcleo`** | **Inferência Indireta (Fora do Vulkan)** — Sondagem `SIGILL` (sem `CPUID`) + *Roofline* FMA com 8 acumuladores independentes |
| **Energia Máxima (Watts / TDP)** | **APU integrada (CPU+GPU): `~15 W` nominal (`cTDP 10–25 W`)** *(catálogo; sem medição elétrica real)* | **Inferência Indireta (Fora do Vulkan)** — *Lookup* pelo PCI ID da APU (Watts reais exigem sensor físico/RAPL) |

---

## 3. Evidências Experimentais das Inferências Indiretas (Fora do Vulkan)

### 3.1. *Pointer Chasing* — Latência por Acesso vs. Tamanho do Buffer (Detecção de Caches L1d / L2 / L3)

Cada acesso depende do endereço retornado pelo acesso anterior (`idx = buf[idx]`) em um passo de `64 bytes` (1 linha de cache), neutralizando o *prefetcher* e revelando os degraus físicos da hierarquia de memória:

| Tamanho do Buffer | Latência Média | Nível de Memória Inferido |
| :---: | :---: | :--- |
| `4.00 KiB` | `1.25 ns/acesso` | Dentro da **Cache L1d** (por núcleo) |
| `8.00 KiB` | `1.26 ns/acesso` | Dentro da **Cache L1d** (por núcleo) |
| `16.00 KiB` | `1.25 ns/acesso` | Dentro da **Cache L1d** (por núcleo) |
| **`32.00 KiB`** | **`1.25 ns/acesso`** | **Fronteira superior da Cache L1d (`32 KiB`)** |
| `64.00 KiB` | `2.82 ns/acesso` | Dentro da **Cache L2** (por núcleo) |
| `128.00 KiB` | `3.21 ns/acesso` | Dentro da **Cache L2** (por núcleo) |
| `256.00 KiB` | `3.34 ns/acesso` | Dentro da **Cache L2** (por núcleo) |
| **`512.00 KiB`** | **`5.70 ns/acesso`** | **Fronteira superior da Cache L2 (`512 KiB`)** *(início de conflito de associatividade)* |
| `1.00 MiB` | `9.56 ns/acesso` | Dentro da **Cache L3** (compartilhada no CCX) |
| `2.00 MiB` | `10.69 ns/acesso` | Dentro da **Cache L3** (compartilhada no CCX) |
| **`4.00 MiB`** | **`24.84 ns/acesso`** | **Fronteira superior da Cache L3 visível a 1 thread (`4 MiB`/CCX)** |
| `8.00 MiB` | `77.38 ns/acesso` | **Memória Principal (RAM)** |
| `16.00 MiB` | `89.76 ns/acesso` | **Memória Principal (RAM)** |
| `32.00 MiB` | `97.27 ns/acesso` | **Memória Principal (RAM)** |

> **Nota arquitetural (AMD Zen 2):** Processadores Ryzen 5000U (Lucienne/Zen 2) organizam os 6 núcleos em **2 CCXs de 3 núcleos**, cada um com `4 MiB` de L3 (`8 MiB` no total). Como o *Pointer Chasing* roda em 1 thread, ele mede exatamente os `4 MiB` do CCX local.

---

### 3.2. Escalabilidade Multi-Thread — Duplo Kernel (Detecção de Núcleos Físicos vs. Threads SMT)

- **Kernel SIMD FMA (AVX2 256-bit saturado):** ocupa 100% das unidades vetoriais de cada núcleo físico — cresce forte até **`6 threads`** (`565.9 GF/s`) e sofre queda imediata em **`7 threads`** (`428.0 GF/s`) quando dois threads passam a disputar as mesmas unidades FMA de um núcleo físico.
- **Kernel Escalar:** tem bolhas de latência que o SMT consegue preencher — continua crescendo até **`12 threads`** (`54.7 GO/s`) e cai abruptamente em **`13 threads`** (`38.4 GO/s`) por contenção do escalonador.

| Threads | SIMD FMA (Speedup) | Escalar (Speedup) | Interpretação |
| :---: | :---: | :---: | :--- |
| `1` | `86.8 GF/s` (`1.00×`) | `4.5 GO/s` (`1.00×`) | Núcleos físicos (SIMD escala) |
| `2` | `197.7 GF/s` (`2.28×`) | `10.0 GO/s` (`2.21×`) | Núcleos físicos (SIMD escala) |
| `3` | `262.6 GF/s` (`3.03×`) | `14.2 GO/s` (`3.14×`) | Núcleos físicos (SIMD escala) |
| `4` | `389.3 GF/s` (`4.49×`) | `21.1 GO/s` (`4.67×`) | Núcleos físicos (SIMD escala) |
| `5` | `482.0 GF/s` (`5.56×`) | `25.5 GO/s` (`5.64×`) | Núcleos físicos (SIMD escala) |
| **`6`** | **`565.9 GF/s` (`6.52×`)** | **`30.3 GO/s` (`6.72×`)** | **Limite de núcleos físicos (`6 cores`)** |
| `7` | `428.0 GF/s` (`4.93×`) | `34.1 GO/s` (`7.56×`) | SMT (SIMD satura; escalar sobe) |
| `8` | `481.7 GF/s` (`5.55×`) | `39.7 GO/s` (`8.79×`) | SMT (SIMD satura; escalar sobe) |
| `9` | `535.8 GF/s` (`6.18×`) | `45.4 GO/s` (`10.05×`) | SMT (SIMD satura; escalar sobe) |
| `10` | `582.6 GF/s` (`6.71×`) | `46.9 GO/s` (`10.40×`) | SMT (SIMD satura; escalar sobe) |
| `11` | `600.0 GF/s` (`6.91×`) | `52.4 GO/s` (`11.62×`) | SMT (SIMD satura; escalar sobe) |
| **`12`** | **`643.1 GF/s` (`7.41×`)** | **`54.7 GO/s` (`12.12×`)** | **Limite de threads lógicos (`12 threads SMT`)** |
| `13` | `559.8 GF/s` (`6.45×`) | `38.4 GO/s` (`8.51×`) | Saturação / contenção de SO |
| `14` | `508.4 GF/s` (`5.86×`) | `42.8 GO/s` (`9.49×`) | Saturação / contenção de SO |
| `15` | `593.0 GF/s` (`6.83×`) | `40.1 GO/s` (`8.89×`) | Saturação / contenção de SO |
| `16` | `545.4 GF/s` (`6.29×`) | `40.1 GO/s` (`8.88×`) | Saturação / contenção de SO |

---

### 3.3. Sondagem de Extensões SIMD via `SIGILL` (Sem `CPUID`) + Cálculo de Unidades FMA

Em vez de consultar a instrução `CPUID`, o programa instala um tratador temporário para `SIGILL` (`sigaction` + `sigsetjmp`) e executa uma instrução de cada geração SIMD:

| Extensão SIMD | Largura Vetorial | Resultado da Sondagem (`SIGILL`) |
| :--- | :--- | :--- |
| `SSE2` | `128 bits` (`4 × float32`) | **SIM** (executou sem `SIGILL`) |
| `AVX` | `256 bits` (`8 × float32`) | **SIM** (executou sem `SIGILL`) |
| `AVX2 + FMA` | `256 bits` (`8 × float32`) | **SIM** (executou sem `SIGILL`) |
| `AVX-512F` | `512 bits` (`16 × float32`) | **NÃO** (disparou `SIGILL`) |

Com o pico medido em 1 núcleo (`102.1 GFLOP/s` em `AVX2 + FMA`) e o clock inferido (`3.99 GHz`):

$$\text{Unidades FMA/núcleo} \approx \text{round}\!\left(\frac{102.1}{3.99 \times 2 \times 8}\right) = \text{round}(1.60) = \mathbf{2 \text{ unidades FMA de 256 bits/núcleo}}$$

---

## 4. Como Compilar e Executar `hello-specs.cpp`

```bash
g++ -std=c++17 -O3 -Wall -Wextra -pedantic hello-specs.cpp -lvulkan -pthread -o hello-specs
./hello-specs
```

> **Nota sobre `-O3`:** A flag `-O3` é essencial para que os microbenchmarks de inferência indireta (cadeia de `ADD`, *Pointer Chasing*, *STREAM copy* e *Roofline* AVX2+FMA) meçam o hardware real sem sobrecarga de código não otimizado.
