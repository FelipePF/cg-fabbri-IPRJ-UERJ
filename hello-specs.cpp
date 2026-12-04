// hello-specs.cpp
// Programa didatico em C++17 + Vulkan que realiza diagnostico de hardware em duas fases:
//   Fase 1 — Coleta DIRETA via API Vulkan (Core + extensoes)
//   Fase 2 — Inferencia INDIRETA por microbenchmarks e assinatura de hardware:
//            - Banda de VRAM e Host<->GPU (100% em Vulkan via vkCmdCopyBuffer + Timestamps)
//            - Clock da CPU (cadeia serial dependente de instrucoes de latencia conhecida)
//            - Hierarquia de Cache L1/L2/L3 (Pointer Chasing / permutacao ciclica aleatoria)
//            - Cores fisicos e Threads SMT (curva de escalabilidade multi-thread)
//            - Unidades FP SIMD (sondagem SIGILL sem CPUID + Roofline GFLOP/s em 1 nucleo)
//            - Banda de RAM (STREAM copy multi-thread em buffer maior que a L3)
//            - Familia/TDP de catalogo (lookup table por vendorID:deviceID do Vulkan)
//
// Nenhuma API direta de inventario do SO (/proc/cpuinfo, sysfs, CPUID,
// std::thread::hardware_concurrency, dmidecode) e utilizada.
//
// Compilacao (Linux):
//   g++ -std=c++17 -O3 -Wall -Wextra -pedantic hello-specs.cpp -lvulkan -pthread -o hello-specs
//
// Execucao:
//   ./hello-specs

#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <setjmp.h>
#define HELLO_SPECS_X86_64 1
#else
#define HELLO_SPECS_X86_64 0
#endif

namespace {

// ============================================================================
// Utilitarios de formatacao UTF-8 e tabelas didaticas
// ============================================================================

size_t utf8DisplayWidth(const std::string& s) {
    size_t count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

std::string padRight(const std::string& s, size_t width) {
    size_t len = utf8DisplayWidth(s);
    if (len >= width) {
        return s;
    }
    return s + std::string(width - len, ' ');
}

std::string repeatStr(const std::string& s, size_t count) {
    std::string out;
    out.reserve(s.size() * count);
    for (size_t i = 0; i < count; ++i) {
        out += s;
    }
    return out;
}

std::vector<std::string> splitUtf8Chunk(const std::string& word, size_t maxWidth) {
    std::vector<std::string> chunks;
    std::string cur;
    size_t curWidth = 0;

    for (size_t i = 0; i < word.size(); ) {
        unsigned char c = static_cast<unsigned char>(word[i]);
        size_t charLen = 1;
        if ((c & 0x80) == 0x00)      charLen = 1;
        else if ((c & 0xE0) == 0xC0) charLen = 2;
        else if ((c & 0xF0) == 0xE0) charLen = 3;
        else if ((c & 0xF8) == 0xF0) charLen = 4;

        if (i + charLen > word.size()) {
            charLen = word.size() - i;
        }

        if (curWidth + 1 > maxWidth && !cur.empty()) {
            chunks.push_back(cur);
            cur.clear();
            curWidth = 0;
        }
        cur.append(word, i, charLen);
        ++curWidth;
        i += charLen;
    }
    if (!cur.empty()) {
        chunks.push_back(cur);
    }
    return chunks;
}

std::vector<std::string> wrapText(const std::string& text, size_t maxWidth) {
    std::vector<std::string> lines;
    if (text.empty() || maxWidth == 0) {
        lines.emplace_back("");
        return lines;
    }

    std::istringstream iss(text);
    std::string word;
    std::string current;

    while (iss >> word) {
        size_t wordW = utf8DisplayWidth(word);
        if (wordW > maxWidth) {
            if (!current.empty()) {
                lines.push_back(current);
                current.clear();
            }
            auto parts = splitUtf8Chunk(word, maxWidth);
            for (size_t i = 0; i + 1 < parts.size(); ++i) {
                lines.push_back(parts[i]);
            }
            current = parts.back();
            continue;
        }

        size_t curW = utf8DisplayWidth(current);
        if (current.empty()) {
            current = word;
        } else if (curW + 1 + wordW <= maxWidth) {
            current += " " + word;
        } else {
            lines.push_back(current);
            current = word;
        }
    }
    if (!current.empty()) {
        lines.push_back(current);
    }
    return lines;
}

struct Table {
    std::vector<std::string> headers;
    std::vector<size_t> widths;
    std::vector<std::vector<std::string>> rows;

    void print(std::ostream& os) const {
        auto printRule = [&](const std::string& left,
                             const std::string& mid,
                             const std::string& right,
                             const std::string& fill) {
            os << left;
            for (size_t i = 0; i < widths.size(); ++i) {
                os << repeatStr(fill, widths[i] + 2);
                os << (i + 1 < widths.size() ? mid : right);
            }
            os << "\n";
        };

        auto printRow = [&](const std::vector<std::string>& cols) {
            std::vector<std::vector<std::string>> wrapped(widths.size());
            size_t maxLines = 1;
            for (size_t i = 0; i < widths.size(); ++i) {
                std::string cell = (i < cols.size()) ? cols[i] : "";
                wrapped[i] = wrapText(cell, widths[i]);
                maxLines = std::max(maxLines, wrapped[i].size());
            }
            for (size_t line = 0; line < maxLines; ++line) {
                os << "│";
                for (size_t i = 0; i < widths.size(); ++i) {
                    std::string part = (line < wrapped[i].size()) ? wrapped[i][line] : "";
                    os << " " << padRight(part, widths[i]) << " │";
                }
                os << "\n";
            }
        };

        printRule("┌", "┬", "┐", "─");
        printRow(headers);
        printRule("├", "┼", "┤", "─");
        for (size_t r = 0; r < rows.size(); ++r) {
            printRow(rows[r]);
            if (r + 1 < rows.size()) {
                printRule("├", "┼", "┤", "─");
            }
        }
        printRule("└", "┴", "┘", "─");
    }
};

void printSectionTitle(std::ostream& os, const std::string& title) {
    os << "\n";
    os << "═" << repeatStr("═", 96) << "═\n";
    os << "  " << title << "\n";
    os << "═" << repeatStr("═", 96) << "═\n";
}

// ============================================================================
// Utilitarios de formatacao de dados
// ============================================================================

std::string formatBytes(vk::DeviceSize bytes) {
    constexpr double KiB = 1024.0;
    constexpr double MiB = 1024.0 * KiB;
    constexpr double GiB = 1024.0 * MiB;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<vk::DeviceSize>(GiB)) {
        oss << (static_cast<double>(bytes) / GiB) << " GiB ("
            << static_cast<uint64_t>(bytes / MiB) << " MiB)";
    } else if (bytes >= static_cast<vk::DeviceSize>(MiB)) {
        oss << (static_cast<double>(bytes) / MiB) << " MiB";
    } else if (bytes >= static_cast<vk::DeviceSize>(KiB)) {
        oss << (static_cast<double>(bytes) / KiB) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

std::string formatDouble(double val, int precision = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << val;
    return oss.str();
}

std::string formatVersion(uint32_t v) {
    std::ostringstream oss;
    oss << VK_API_VERSION_MAJOR(v) << "."
        << VK_API_VERSION_MINOR(v) << "."
        << VK_API_VERSION_PATCH(v);
    return oss.str();
}

std::string formatHex(uint32_t v, int width = 4) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::uppercase << std::setfill('0') << std::setw(width) << v;
    return oss.str();
}

std::string vendorNameFromId(uint32_t vendorId) {
    switch (vendorId) {
        case 0x1002: return "AMD";
        case 0x10DE: return "NVIDIA";
        case 0x8086: return "Intel";
        case 0x13B5: return "ARM";
        case 0x5143: return "Qualcomm";
        case 0x106B: return "Apple";
        case 0x10005: return "Mesa (Software/Lavapipe)";
        default: return "Outro";
    }
}

std::string deviceTypeToString(vk::PhysicalDeviceType type) {
    switch (type) {
        case vk::PhysicalDeviceType::eIntegratedGpu: return "GPU Integrada (iGPU)";
        case vk::PhysicalDeviceType::eDiscreteGpu:   return "GPU Dedicada (dGPU)";
        case vk::PhysicalDeviceType::eVirtualGpu:    return "GPU Virtual";
        case vk::PhysicalDeviceType::eCpu:           return "CPU (Implementação Vulkan em Software)";
        default:                                     return "Outro";
    }
}

std::string formatDriverVersion(uint32_t vendorId, uint32_t driverVersion) {
    std::ostringstream oss;
    if (vendorId == 0x10DE) {
        uint32_t major = (driverVersion >> 22) & 0x3FF;
        uint32_t minor = (driverVersion >> 14) & 0xFF;
        uint32_t sub   = (driverVersion >> 6) & 0xFF;
        oss << major << "." << minor << "." << sub;
    } else {
        oss << formatVersion(driverVersion);
    }
    return oss.str();
}

std::string queueFlagsToString(vk::QueueFlags flags) {
    std::vector<std::string> parts;
    if (flags & vk::QueueFlagBits::eGraphics)      parts.emplace_back("Graphics");
    if (flags & vk::QueueFlagBits::eCompute)       parts.emplace_back("Compute");
    if (flags & vk::QueueFlagBits::eTransfer)      parts.emplace_back("Transfer");
    if (flags & vk::QueueFlagBits::eSparseBinding) parts.emplace_back("Sparse");
    if (flags & vk::QueueFlagBits::eProtected)     parts.emplace_back("Protected");
#ifdef VK_KHR_video_decode_queue
    if (flags & vk::QueueFlagBits::eVideoDecodeKHR) parts.emplace_back("VideoDecode");
#endif
#ifdef VK_KHR_video_encode_queue
    if (flags & vk::QueueFlagBits::eVideoEncodeKHR) parts.emplace_back("VideoEncode");
#endif

    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) out += ", ";
        out += parts[i];
    }
    return out.empty() ? "Nenhuma" : out;
}

double medianOf(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t mid = vals.size() / 2;
    if (vals.size() % 2 == 1) return vals[mid];
    return 0.5 * (vals[mid - 1] + vals[mid]);
}

// ============================================================================
// Lookup indireto por assinatura Vulkan (vendorID:deviceID)
// ============================================================================

struct CatalogHint {
    bool found = false;
    std::string family;
    std::string apuCpuHint;
    std::string tdpCatalog;
};

CatalogHint lookupDeviceCatalog(uint32_t vendorId, uint32_t deviceId) {
    if (vendorId == 0x1002) {
        switch (deviceId) {
            case 0x164C:
                return {true,
                        "AMD Lucienne (Vega / GCN5, APU mobile 7nm)",
                        "Família AMD Ryzen 5000U (ex.: Ryzen 3 5300U / Ryzen 5 5500U / Ryzen 7 5700U)",
                        "APU integrada (CPU+GPU): ~15 W nominal (cTDP 10–25 W)"};
            case 0x1636:
                return {true,
                        "AMD Renoir (Vega / GCN5, APU mobile 7nm)",
                        "Família AMD Ryzen 4000U/H",
                        "APU integrada (CPU+GPU): 15–45 W conforme modelo"};
            case 0x1638:
                return {true,
                        "AMD Cezanne / Barcelo (Vega / GCN5)",
                        "Família AMD Ryzen 5000U/H (Zen 3)",
                        "APU integrada (CPU+GPU): 15–45 W conforme modelo"};
            default:
                break;
        }
    }
    return {};
}

// ============================================================================
// FASE 1: Coleta DIRETA via API Vulkan
// ============================================================================

struct HeapInfo {
    uint32_t index = 0;
    vk::DeviceSize size = 0;
    bool deviceLocal = false;
    bool hasBudget = false;
    vk::DeviceSize budget = 0;
    vk::DeviceSize usage = 0;
};

struct VulkanBandwidthResult {
    bool vramOk = false;
    double vramBandwidthGBs = 0.0;
    vk::DeviceSize vramBufferBytes = 0;

    bool hostToDevOk = false;
    double hostToDevGBs = 0.0;

    bool devToHostOk = false;
    double devToHostGBs = 0.0;
};

struct VulkanDeviceReport {
    vk::PhysicalDevice handle;
    vk::PhysicalDeviceProperties props{};
    bool hasDriverProps = false;
    vk::PhysicalDeviceDriverProperties driverProps{};

    bool hasSubgroupProps = false;
    vk::PhysicalDeviceSubgroupProperties subgroupProps{};

    bool hasSubgroupSizeCtrl = false;
    vk::PhysicalDeviceSubgroupSizeControlProperties subgroupSizeCtrl{};

    bool hasPciBusInfo = false;
    vk::PhysicalDevicePCIBusInfoPropertiesEXT pciBusInfo{};

    bool hasAmdShaderCore = false;
    vk::PhysicalDeviceShaderCorePropertiesAMD amdShaderCore{};

    bool hasAmdShaderCore2 = false;
    vk::PhysicalDeviceShaderCoreProperties2AMD amdShaderCore2{};

    bool hasNvShaderSm = false;
    vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV nvShaderSm{};

    std::vector<HeapInfo> heaps;
    vk::DeviceSize totalDeviceLocalBytes = 0;
    vk::DeviceSize totalHostHeapBytes = 0;

    std::vector<vk::QueueFamilyProperties> queueFamilies;
    size_t extensionCount = 0;

    VulkanBandwidthResult bw{};
    CatalogHint catalog{};
};

VulkanDeviceReport inspectPhysicalDevice(const vk::PhysicalDevice& phys, uint32_t instanceApiVersion) {
    VulkanDeviceReport report;
    report.handle = phys;
    report.props = phys.getProperties();
    report.catalog = lookupDeviceCatalog(report.props.vendorID, report.props.deviceID);

    std::vector<vk::ExtensionProperties> exts = phys.enumerateDeviceExtensionProperties();
    report.extensionCount = exts.size();
    std::unordered_set<std::string> extSet;
    for (const auto& e : exts) {
        extSet.emplace(e.extensionName.data());
    }

    auto hasExt = [&](const char* name) {
        return extSet.find(name) != extSet.end();
    };

    const uint32_t effectiveApi = std::min(instanceApiVersion, report.props.apiVersion);

    if (effectiveApi >= VK_API_VERSION_1_1) {
        vk::PhysicalDeviceProperties2 props2{};
        void** pNextTail = &props2.pNext;

        auto appendNext = [&](auto& structRef) {
            structRef.pNext = nullptr;
            *pNextTail = &structRef;
            pNextTail = &structRef.pNext;
        };

        report.hasSubgroupProps = true;
        appendNext(report.subgroupProps);

        if (effectiveApi >= VK_API_VERSION_1_2 || hasExt(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME)) {
            report.hasDriverProps = true;
            appendNext(report.driverProps);
        }

        if (effectiveApi >= VK_API_VERSION_1_3 || hasExt(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) {
            report.hasSubgroupSizeCtrl = true;
            appendNext(report.subgroupSizeCtrl);
        }

        if (hasExt(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) {
            report.hasPciBusInfo = true;
            appendNext(report.pciBusInfo);
        }

        if (hasExt(VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME)) {
            report.hasAmdShaderCore = true;
            appendNext(report.amdShaderCore);
        }

        if (hasExt(VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME)) {
            report.hasAmdShaderCore2 = true;
            appendNext(report.amdShaderCore2);
        }

        if (hasExt(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME)) {
            report.hasNvShaderSm = true;
            appendNext(report.nvShaderSm);
        }

        phys.getProperties2(&props2);
        report.props = props2.properties;
    }

    vk::PhysicalDeviceMemoryProperties memProps{};
    vk::PhysicalDeviceMemoryBudgetPropertiesEXT budgetProps{};
    bool hasBudget = false;

    if (effectiveApi >= VK_API_VERSION_1_1 && hasExt(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        vk::PhysicalDeviceMemoryProperties2 memProps2{};
        memProps2.pNext = &budgetProps;
        phys.getMemoryProperties2(&memProps2);
        memProps = memProps2.memoryProperties;
        hasBudget = true;
    } else {
        memProps = phys.getMemoryProperties();
    }

    for (uint32_t i = 0; i < memProps.memoryHeapCount; ++i) {
        HeapInfo hi;
        hi.index = i;
        hi.size = memProps.memoryHeaps[i].size;
        hi.deviceLocal = static_cast<bool>(
            memProps.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal
        );
        hi.hasBudget = hasBudget;
        if (hasBudget) {
            hi.budget = budgetProps.heapBudget[i];
            hi.usage = budgetProps.heapUsage[i];
        }
        if (hi.deviceLocal) {
            report.totalDeviceLocalBytes += hi.size;
        } else {
            report.totalHostHeapBytes += hi.size;
        }
        report.heaps.push_back(hi);
    }

    report.queueFamilies = phys.getQueueFamilyProperties();
    return report;
}

// ============================================================================
// FASE 2A: Inferencia INDIRETA de Banda de VRAM e Host<->GPU (100% em Vulkan)
// ============================================================================

uint32_t findMemoryType(const vk::PhysicalDeviceMemoryProperties& memProps,
                        uint32_t typeFilter,
                        vk::MemoryPropertyFlags required,
                        vk::MemoryPropertyFlags forbidden = {}) {
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        bool typeOk = (typeFilter & (1u << i)) != 0;
        bool reqOk = (memProps.memoryTypes[i].propertyFlags & required) == required;
        bool forbOk = (memProps.memoryTypes[i].propertyFlags & forbidden) == vk::MemoryPropertyFlags{};
        if (typeOk && reqOk && forbOk) {
            return i;
        }
    }
    return UINT32_MAX;
}

VulkanBandwidthResult benchmarkVulkanBandwidth(const vk::PhysicalDevice& phys,
                                               const vk::PhysicalDeviceProperties& props) {
    VulkanBandwidthResult res;
    if (props.limits.timestampPeriod <= 0.0f) {
        return res;
    }

    auto qfams = phys.getQueueFamilyProperties();
    uint32_t queueFamilyIndex = UINT32_MAX;
    for (uint32_t i = 0; i < qfams.size(); ++i) {
        if (qfams[i].timestampValidBits > 0 &&
            (qfams[i].queueFlags & (vk::QueueFlagBits::eTransfer | vk::QueueFlagBits::eCompute | vk::QueueFlagBits::eGraphics))) {
            queueFamilyIndex = i;
            if (qfams[i].queueFlags & vk::QueueFlagBits::eCompute) {
                break; // Preferencia por fila Compute/Graphics com suporte completo a timestamps
            }
        }
    }
    if (queueFamilyIndex == UINT32_MAX) {
        return res;
    }

    try {
        float priority = 1.0f;
        vk::DeviceQueueCreateInfo qci({}, queueFamilyIndex, 1, &priority);
        vk::DeviceCreateInfo dci({}, 1, &qci);
        vk::Device device = phys.createDevice(dci);
        vk::Queue queue = device.getQueue(queueFamilyIndex, 0);

        vk::CommandPool cmdPool = device.createCommandPool(
            vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eResetCommandBuffer, queueFamilyIndex)
        );
        vk::CommandBuffer cmd = device.allocateCommandBuffers(
            vk::CommandBufferAllocateInfo(cmdPool, vk::CommandBufferLevel::ePrimary, 1)
        )[0];
        vk::QueryPool queryPool = device.createQueryPool(
            vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, 2)
        );

        auto memProps = phys.getMemoryProperties();

        // Buffer de 64 MiB (bem maior que caches L1/L2 da GPU)
        constexpr vk::DeviceSize bufSize = 64ull * 1024ull * 1024ull;
        res.vramBufferBytes = bufSize;

        struct BufAlloc {
            vk::Buffer buf;
            vk::DeviceMemory mem;
        };

        auto createBuf = [&](vk::MemoryPropertyFlags req, vk::MemoryPropertyFlags forb) -> BufAlloc {
            BufAlloc out{};
            out.buf = device.createBuffer(vk::BufferCreateInfo(
                {}, bufSize, vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
                vk::SharingMode::eExclusive
            ));
            auto reqs = device.getBufferMemoryRequirements(out.buf);
            uint32_t memIdx = findMemoryType(memProps, reqs.memoryTypeBits, req, forb);
            if (memIdx == UINT32_MAX) {
                memIdx = findMemoryType(memProps, reqs.memoryTypeBits, req);
            }
            if (memIdx == UINT32_MAX) {
                device.destroyBuffer(out.buf);
                out.buf = nullptr;
                return out;
            }
            out.mem = device.allocateMemory(vk::MemoryAllocateInfo(reqs.size, memIdx));
            device.bindBufferMemory(out.buf, out.mem, 0);
            return out;
        };

        auto destroyBuf = [&](BufAlloc& b) {
            if (b.buf) device.destroyBuffer(b.buf);
            if (b.mem) device.freeMemory(b.mem);
            b.buf = nullptr;
            b.mem = nullptr;
        };

        auto measureCopyGBs = [&](vk::Buffer src, vk::Buffer dst, double trafficMultiplier) -> double {
            std::vector<double> samples;
            constexpr int warmup = 2;
            constexpr int runs = 6;
            vk::BufferCopy region(0, 0, bufSize);

            for (int i = 0; i < warmup + runs; ++i) {
                cmd.reset();
                cmd.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
                cmd.resetQueryPool(queryPool, 0, 2);
                cmd.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, queryPool, 0);
                cmd.copyBuffer(src, dst, 1, &region);
                cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, queryPool, 1);
                cmd.end();

                vk::SubmitInfo si(0, nullptr, nullptr, 1, &cmd);
                queue.submit(si, nullptr);
                queue.waitIdle();

                uint64_t timestamps[2] = {0, 0};
                auto qr = device.getQueryPoolResults(
                    queryPool, 0, 2, sizeof(timestamps), timestamps, sizeof(uint64_t),
                    vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait
                );
                if (qr == vk::Result::eSuccess && timestamps[1] > timestamps[0] && i >= warmup) {
                    double elapsedNs = static_cast<double>(timestamps[1] - timestamps[0]) *
                                       static_cast<double>(props.limits.timestampPeriod);
                    double bytesMoved = static_cast<double>(bufSize) * trafficMultiplier;
                    samples.push_back(bytesMoved / elapsedNs); // Bytes/ns == GB/s (base 10)
                }
            }
            return medianOf(samples);
        };

        // 1) DEVICE_LOCAL -> DEVICE_LOCAL (leitura + escrita na VRAM = 2 * bufSize)
        BufAlloc devA = createBuf(vk::MemoryPropertyFlagBits::eDeviceLocal, vk::MemoryPropertyFlagBits::eHostVisible);
        BufAlloc devB = createBuf(vk::MemoryPropertyFlagBits::eDeviceLocal, vk::MemoryPropertyFlagBits::eHostVisible);
        if (devA.buf && devB.buf) {
            res.vramBandwidthGBs = measureCopyGBs(devA.buf, devB.buf, 2.0);
            res.vramOk = (res.vramBandwidthGBs > 0.0);
        }

        // 2) HOST_VISIBLE -> DEVICE_LOCAL e volta (banda unidirecional = 1 * bufSize)
        BufAlloc hostBuf = createBuf(
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
            vk::MemoryPropertyFlagBits::eDeviceLocal
        );
        if (hostBuf.buf && devA.buf) {
            void* mapped = device.mapMemory(hostBuf.mem, 0, bufSize);
            std::memset(mapped, 0x5A, static_cast<size_t>(bufSize));
            device.unmapMemory(hostBuf.mem);

            res.hostToDevGBs = measureCopyGBs(hostBuf.buf, devA.buf, 1.0);
            res.hostToDevOk = (res.hostToDevGBs > 0.0);

            res.devToHostGBs = measureCopyGBs(devA.buf, hostBuf.buf, 1.0);
            res.devToHostOk = (res.devToHostGBs > 0.0);
        }

        destroyBuf(hostBuf);
        destroyBuf(devB);
        destroyBuf(devA);
        device.destroyQueryPool(queryPool);
        device.destroyCommandPool(cmdPool);
        device.destroy();
    } catch (...) {
        // Falha graciosa se o dispositivo nao suportar a alocacao
    }

    return res;
}

// ============================================================================
// FASE 2B: Inferencia INDIRETA na CPU / RAM (fora do Vulkan, sem SO/CPUID)
// ============================================================================

// --- 1. Clock da CPU (GHz) via cadeia serial dependente de ADD (1 ciclo) ---
double inferCpuClockGHz() {
    using Clock = std::chrono::steady_clock;
    constexpr uint64_t outerIters = 15000000ULL;
    constexpr uint64_t addsPerIter = 16ULL;
    constexpr uint64_t totalAdds = outerIters * addsPerIter;

    std::vector<double> samplesGHz;
    for (int run = 0; run < 5; ++run) {
        uint64_t x = 1;
        auto t0 = Clock::now();
        for (uint64_t i = 0; i < outerIters; ++i) {
#if HELLO_SPECS_X86_64
            __asm__ __volatile__(
                "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t"
                "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t"
                "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t"
                "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t" "addq $1, %0\n\t"
                : "+r"(x)
                :
                : "cc"
            );
#else
            volatile uint64_t v = x;
            for (int k = 0; k < 16; ++k) v = v + 1;
            x = v;
#endif
        }
        auto t1 = Clock::now();
        volatile uint64_t sink = x;
        (void)sink;

        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        if (ns > 0.0 && run >= 1) {
            samplesGHz.push_back(static_cast<double>(totalAdds) / ns); // ciclos / ns == GHz
        }
    }
    return medianOf(samplesGHz);
}

// --- 2. Hierarquia de Cache (L1d, L2, L3) via Pointer Chasing ---
struct CacheSample {
    size_t sizeBytes = 0;
    double latencyNs = 0.0;
};

struct CacheInference {
    std::vector<CacheSample> samples;
    size_t inferredL1dBytes = 0;
    size_t inferredL2Bytes = 0;
    size_t inferredL3Bytes = 0;
    double l1LatencyNs = 0.0;
    double l2LatencyNs = 0.0;
    double l3LatencyNs = 0.0;
    double ramLatencyNs = 0.0;
};

CacheInference inferCpuCaches() {
    using Clock = std::chrono::steady_clock;
    CacheInference out;

    constexpr size_t strideBytes = 64; // 1 linha de cache tipica
    constexpr size_t strideWords = strideBytes / sizeof(uint32_t);

    // Tamanhos de 4 KiB ate 32 MiB
    const std::vector<size_t> sizesKiB = {
        4, 8, 16, 32, 64, 128, 256, 512,
        1024, 2048, 4096, 8192, 16384, 32768
    };

    uint64_t rngState = 0x9E3779B97F4A7C15ULL;
    auto nextRand = [&]() -> uint64_t {
        rngState ^= rngState >> 12;
        rngState ^= rngState << 25;
        rngState ^= rngState >> 27;
        return rngState * 2685821657736338717ULL;
    };

    for (size_t kb : sizesKiB) {
        size_t bytes = kb * 1024ULL;
        size_t numNodes = bytes / strideBytes;
        std::vector<uint32_t> buf(numNodes * strideWords, 0);

        // Permutacao ciclica aleatoria (algoritmo de Sattolo): visita todos os nos em 1 unico ciclo
        std::vector<uint32_t> perm(numNodes);
        std::iota(perm.begin(), perm.end(), 0u);
        for (size_t i = numNodes - 1; i > 0; --i) {
            size_t j = static_cast<size_t>(nextRand() % i);
            std::swap(perm[i], perm[j]);
        }
        for (size_t i = 0; i < numNodes; ++i) {
            buf[static_cast<size_t>(perm[i]) * strideWords] =
                static_cast<uint32_t>(perm[(i + 1) % numNodes] * strideWords);
        }

        // Menos passos para buffers grandes (mantem tempo total < 1s)
        uint64_t steps = (kb <= 512) ? 2000000ULL : (kb <= 4096 ? 1000000ULL : 400000ULL);

        // Warmup
        uint32_t idx = 0;
        for (size_t w = 0; w < std::min<size_t>(numNodes * 2, 100000); ++w) {
            idx = buf[idx];
        }

        auto t0 = Clock::now();
        for (uint64_t s = 0; s < steps; s += 8) {
            idx = buf[idx]; idx = buf[idx]; idx = buf[idx]; idx = buf[idx];
            idx = buf[idx]; idx = buf[idx]; idx = buf[idx]; idx = buf[idx];
        }
        auto t1 = Clock::now();
        volatile uint32_t sink = idx;
        (void)sink;

        double nsPerAccess = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                             static_cast<double>(steps);
        out.samples.push_back({bytes, nsPerAccess});
    }

    // Detecta os 3 degraus principais de latencia (L1d, L2, L3 por CCX/core)
    // Observacao fisica: exatamente no tamanho da cache (ex.: 512 KiB para L2 de 512 KiB ou
    // 4 MiB para L3 de 4 MiB por CCX), conflitos de associatividade geram misses parciais e
    // latencia intermediaria; o salto definitivo para o proximo patamar confirma o limite.
    if (out.samples.size() >= 6) {
        out.l1LatencyNs = out.samples.front().latencyNs;
        out.ramLatencyNs = out.samples.back().latencyNs;

        // 1) L1d: maior tamanho onde a latencia ainda fica proxima do patamar L1 (< 1.5x L1)
        size_t l1Idx = 0;
        for (size_t i = 0; i < out.samples.size() && out.samples[i].sizeBytes <= 128 * 1024; ++i) {
            if (out.samples[i].latencyNs <= out.l1LatencyNs * 1.5) {
                l1Idx = i;
            } else {
                break;
            }
        }
        out.inferredL1dBytes = out.samples[l1Idx].sizeBytes;

        // 2) L2: primeiro patamar estavel apos L1d; limite superior inclui o ponto de transicao
        //    parcial quando o salto seguinte ultrapassa 2.2x a base da L2
        size_t l2Start = std::min(l1Idx + 1, out.samples.size() - 1);
        out.l2LatencyNs = out.samples[l2Start].latencyNs;
        size_t l2Idx = l2Start;
        for (size_t i = l2Start; i < out.samples.size() && out.samples[i].sizeBytes <= 2048 * 1024; ++i) {
            if (out.samples[i].latencyNs <= out.l2LatencyNs * 2.15) {
                l2Idx = i;
            } else {
                break;
            }
        }
        out.inferredL2Bytes = out.samples[l2Idx].sizeBytes;

        // 3) L3 (visivel a 1 thread / 1 CCX): apos L2 ate antes da latencia atingir > 55% da RAM
        size_t l3Start = std::min(l2Idx + 1, out.samples.size() - 1);
        out.l3LatencyNs = out.samples[l3Start].latencyNs;
        size_t l3Idx = l3Start;
        for (size_t i = l3Start; i < out.samples.size(); ++i) {
            if (out.samples[i].latencyNs < out.ramLatencyNs * 0.55) {
                l3Idx = i;
            } else {
                break;
            }
        }
        if (l3Idx >= l3Start && out.samples[l3Idx].sizeBytes > out.inferredL2Bytes) {
            out.inferredL3Bytes = out.samples[l3Idx].sizeBytes;
        }
    }

    return out;
}

// --- 3. Cores Fisicos e Threads Logicos (SMT) via Escalabilidade Multi-Thread ---
// Tecnica de duplo kernel (sem hardware_concurrency / CPUID):
//   - Kernel A (SIMD FMA saturado): ocupa 100% das unidades FMA do nucleo fisico;
//     escala forte ate o numero de NUCLEOS FISICOS e satura quando entra em SMT.
//   - Kernel B (Escalar com latencia): permite que o SMT esconda bolhas do pipeline;
//     continua crescendo ate o numero de THREADS LOGICOS (SMT) e cai acima disso.
struct CoreScalingSample {
    int threads = 0;
    double simdGFlops = 0.0;
    double simdSpeedup = 0.0;
    double scalarGOps = 0.0;
    double scalarSpeedup = 0.0;
};

struct CoreInference {
    std::vector<CoreScalingSample> samples;
    int inferredPhysicalCores = 1;
    int inferredLogicalThreads = 1;
};

#if HELLO_SPECS_X86_64
__attribute__((noinline, target("avx2,fma")))
static float runAvx2SaturatedWork(uint64_t iters) {
    __m256 a = _mm256_set1_ps(1.0000001f);
    __m256 b = _mm256_set1_ps(0.0000001f);
    __m256 v0 = _mm256_set1_ps(1.0f), v1 = _mm256_set1_ps(1.1f);
    __m256 v2 = _mm256_set1_ps(1.2f), v3 = _mm256_set1_ps(1.3f);
    __m256 v4 = _mm256_set1_ps(1.4f), v5 = _mm256_set1_ps(1.5f);
    __m256 v6 = _mm256_set1_ps(1.6f), v7 = _mm256_set1_ps(1.7f);
    for (uint64_t i = 0; i < iters; ++i) {
        v0 = _mm256_fmadd_ps(v0, a, b); v1 = _mm256_fmadd_ps(v1, a, b);
        v2 = _mm256_fmadd_ps(v2, a, b); v3 = _mm256_fmadd_ps(v3, a, b);
        v4 = _mm256_fmadd_ps(v4, a, b); v5 = _mm256_fmadd_ps(v5, a, b);
        v6 = _mm256_fmadd_ps(v6, a, b); v7 = _mm256_fmadd_ps(v7, a, b);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
    s = _mm256_add_ps(s, _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7)));
    return _mm256_cvtss_f32(s);
}
#endif

CoreInference inferCpuCores(bool hasAvx2Fma) {
    using Clock = std::chrono::steady_clock;
    CoreInference res;

    auto scalarKernel = [](uint64_t iters) -> double {
        double a = 1.0000001, b = 1.0000002, c = 1.0000003, d = 1.0000004;
        const double k = 0.9999999;
        for (uint64_t i = 0; i < iters; ++i) {
            a = a * k + 0.0000003;
            b = b * k + 0.0000005;
            c = c * k + 0.0000007;
            d = d * k + 0.0000009;
        }
        return a + b + c + d;
    };

    auto simdKernel = [&](uint64_t iters) -> double {
#if HELLO_SPECS_X86_64
        if (hasAvx2Fma) {
            return static_cast<double>(runAvx2SaturatedWork(iters));
        }
#else
        (void)hasAvx2Fma;
#endif
        return scalarKernel(iters);
    };

    const double simdOpsPerIter = hasAvx2Fma ? 128.0 : 8.0;

    // Calibra cada kernel para ~15 ms em 1 thread
    uint64_t simdIters = 5000000ULL;
    {
        auto t0 = Clock::now();
        volatile double sink = simdKernel(simdIters);
        (void)sink;
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (ms > 0.5) {
            simdIters = std::clamp<uint64_t>(
                static_cast<uint64_t>(static_cast<double>(simdIters) * (15.0 / ms)),
                1000000ULL, 40000000ULL);
        }
    }

    uint64_t scalarIters = 10000000ULL;
    {
        auto t0 = Clock::now();
        volatile double sink = scalarKernel(scalarIters);
        (void)sink;
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (ms > 0.5) {
            scalarIters = std::clamp<uint64_t>(
                static_cast<uint64_t>(static_cast<double>(scalarIters) * (15.0 / ms)),
                2000000ULL, 60000000ULL);
        }
    }

    auto runParallel = [&](int t, uint64_t iters, double opsPerIter, auto&& fn) -> double {
        std::atomic<int> ready{0};
        std::atomic<bool> start{false};
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(t));
        std::vector<double> sinks(static_cast<size_t>(t), 0.0);

        for (int i = 0; i < t; ++i) {
            pool.emplace_back([&, i]() {
                ready.fetch_add(1, std::memory_order_release);
                while (!start.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                sinks[static_cast<size_t>(i)] = fn(iters);
            });
        }
        while (ready.load(std::memory_order_acquire) < t) {
            std::this_thread::yield();
        }
        auto t0 = Clock::now();
        start.store(true, std::memory_order_release);
        for (auto& th : pool) th.join();
        double sec = std::chrono::duration<double>(Clock::now() - t0).count();

        volatile double sum = 0.0;
        for (double v : sinks) sum = sum + v;
        (void)sum;

        return (static_cast<double>(t) * static_cast<double>(iters) * opsPerIter) / (sec * 1e9);
    };

    const int maxTestThreads = 16;
    double baseSimd = 0.0;
    double baseScalar = 0.0;

    for (int t = 1; t <= maxTestThreads; ++t) {
        double simdG = runParallel(t, simdIters, simdOpsPerIter, simdKernel);
        double scalG = runParallel(t, scalarIters, 8.0, scalarKernel);
        if (t == 1) {
            baseSimd = simdG;
            baseScalar = scalG;
        }
        res.samples.push_back({
            t,
            simdG,
            (baseSimd > 0.0) ? (simdG / baseSimd) : 1.0,
            scalG,
            (baseScalar > 0.0) ? (scalG / baseScalar) : 1.0
        });
    }

    // 1) Threads logicos (SMT): ponto de pico (ou >= 96% do pico) na curva escalar
    double maxScalarSp = 0.0;
    for (const auto& s : res.samples) maxScalarSp = std::max(maxScalarSp, s.scalarSpeedup);
    int logicalThreads = 1;
    for (const auto& s : res.samples) {
        if (s.scalarSpeedup >= maxScalarSp * 0.96) {
            logicalThreads = s.threads;
            break;
        }
    }
    // Se o proximo T tiver throughput maior ainda (ex.: T=11 e T=12 proximos), pega o pico exato
    int peakScalarT = 1;
    for (const auto& s : res.samples) {
        if (s.scalarSpeedup >= maxScalarSp * 0.999) {
            peakScalarT = s.threads;
        }
    }
    logicalThreads = std::max(logicalThreads, peakScalarT);

    // 2) Nucleos fisicos: ponto onde a curva SIMD saturada atinge o joelho (>= 90% do pico SIMD
    //    e o ganho marginal cai abaixo de 0.25x nos passos seguintes)
    double maxSimdSp = 0.0;
    for (const auto& s : res.samples) maxSimdSp = std::max(maxSimdSp, s.simdSpeedup);
    int physCores = 1;
    for (size_t i = 0; i < res.samples.size(); ++i) {
        if (res.samples[i].simdSpeedup >= maxSimdSp * 0.88) {
            physCores = res.samples[i].threads;
            break;
        }
    }
    if (physCores > logicalThreads) {
        physCores = logicalThreads;
    }

    res.inferredPhysicalCores = physCores;
    res.inferredLogicalThreads = logicalThreads;
    return res;
}

// --- 4. Unidades FP SIMD (Sondagem SIGILL sem CPUID + Roofline GFLOP/s em 1 nucleo) ---
struct SimdInference {
    bool hasSse2 = false;
    bool hasAvx = false;
    bool hasAvx2Fma = false;
    bool hasAvx512 = false;
    int maxVectorBits = 32;
    int lanesFloat32 = 1;
    double singleCoreGFlops = 0.0;
    int estimatedFmaUnitsPerCore = 0;
    std::string widestIsaName = "Escalar (32-bit)";
};

#if HELLO_SPECS_X86_64
static sigjmp_buf gSigIllJump;

static void sigIllHandler(int) {
    siglongjmp(gSigIllJump, 1);
}

__attribute__((noinline, target("sse2")))
static float probeSse2() {
    __m128 a = _mm_set1_ps(1.5f);
    __m128 b = _mm_set1_ps(2.0f);
    __m128 c = _mm_add_ps(a, b);
    return _mm_cvtss_f32(c);
}

__attribute__((noinline, target("avx")))
static float probeAvx() {
    __m256 a = _mm256_set1_ps(1.5f);
    __m256 b = _mm256_set1_ps(2.0f);
    __m256 c = _mm256_add_ps(a, b);
    return _mm256_cvtss_f32(c);
}

__attribute__((noinline, target("avx2,fma")))
static float probeAvx2Fma() {
    __m256 a = _mm256_set1_ps(1.5f);
    __m256 b = _mm256_set1_ps(2.0f);
    __m256 c = _mm256_set1_ps(0.5f);
    __m256 r = _mm256_fmadd_ps(a, b, c);
    return _mm256_cvtss_f32(r);
}

__attribute__((noinline, target("avx512f")))
static float probeAvx512() {
    __m512 a = _mm512_set1_ps(1.5f);
    __m512 b = _mm512_set1_ps(2.0f);
    __m512 c = _mm512_set1_ps(0.5f);
    __m512 r = _mm512_fmadd_ps(a, b, c);
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, r);
    return tmp[0];
}

template <typename Fn>
static bool safeProbeInstruction(Fn fn) {
    struct sigaction sa{};
    struct sigaction oldSa{};
    sa.sa_handler = sigIllHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;

    sigaction(SIGILL, &sa, &oldSa);
    bool ok = false;
    if (sigsetjmp(gSigIllJump, 1) == 0) {
        volatile float v = fn();
        (void)v;
        ok = true;
    }
    sigaction(SIGILL, &oldSa, nullptr);
    return ok;
}

__attribute__((noinline, target("avx2,fma")))
static double benchAvx2FmaGFlops() {
    using Clock = std::chrono::steady_clock;
    constexpr uint64_t iters = 25000000ULL;

    __m256 a = _mm256_set1_ps(1.000001f);
    __m256 b = _mm256_set1_ps(0.000001f);
    __m256 v0 = _mm256_set1_ps(1.0f), v1 = _mm256_set1_ps(1.1f);
    __m256 v2 = _mm256_set1_ps(1.2f), v3 = _mm256_set1_ps(1.3f);
    __m256 v4 = _mm256_set1_ps(1.4f), v5 = _mm256_set1_ps(1.5f);
    __m256 v6 = _mm256_set1_ps(1.6f), v7 = _mm256_set1_ps(1.7f);

    std::vector<double> samples;
    for (int run = 0; run < 4; ++run) {
        auto t0 = Clock::now();
        for (uint64_t i = 0; i < iters; ++i) {
            v0 = _mm256_fmadd_ps(v0, a, b);
            v1 = _mm256_fmadd_ps(v1, a, b);
            v2 = _mm256_fmadd_ps(v2, a, b);
            v3 = _mm256_fmadd_ps(v3, a, b);
            v4 = _mm256_fmadd_ps(v4, a, b);
            v5 = _mm256_fmadd_ps(v5, a, b);
            v6 = _mm256_fmadd_ps(v6, a, b);
            v7 = _mm256_fmadd_ps(v7, a, b);
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        // 8 acumuladores * 8 floats * 2 ops (mul+add) = 128 FLOPs por iteracao
        if (run >= 1 && ns > 0.0) {
            samples.push_back((static_cast<double>(iters) * 128.0) / ns);
        }
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
    sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7)));
    volatile float sink = _mm256_cvtss_f32(sum);
    (void)sink;
    return medianOf(samples);
}

__attribute__((noinline, target("sse2")))
static double benchSse2GFlops() {
    using Clock = std::chrono::steady_clock;
    constexpr uint64_t iters = 25000000ULL;

    __m128 a = _mm_set1_ps(1.000001f);
    __m128 b = _mm_set1_ps(0.000001f);
    __m128 v0 = _mm_set1_ps(1.0f), v1 = _mm_set1_ps(1.1f);
    __m128 v2 = _mm_set1_ps(1.2f), v3 = _mm_set1_ps(1.3f);
    __m128 v4 = _mm_set1_ps(1.4f), v5 = _mm_set1_ps(1.5f);
    __m128 v6 = _mm_set1_ps(1.6f), v7 = _mm_set1_ps(1.7f);

    std::vector<double> samples;
    for (int run = 0; run < 4; ++run) {
        auto t0 = Clock::now();
        for (uint64_t i = 0; i < iters; ++i) {
            v0 = _mm_add_ps(_mm_mul_ps(v0, a), b);
            v1 = _mm_add_ps(_mm_mul_ps(v1, a), b);
            v2 = _mm_add_ps(_mm_mul_ps(v2, a), b);
            v3 = _mm_add_ps(_mm_mul_ps(v3, a), b);
            v4 = _mm_add_ps(_mm_mul_ps(v4, a), b);
            v5 = _mm_add_ps(_mm_mul_ps(v5, a), b);
            v6 = _mm_add_ps(_mm_mul_ps(v6, a), b);
            v7 = _mm_add_ps(_mm_mul_ps(v7, a), b);
        }
        auto t1 = Clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        // 8 acumuladores * 4 floats * 2 ops = 64 FLOPs por iteracao
        if (run >= 1 && ns > 0.0) {
            samples.push_back((static_cast<double>(iters) * 64.0) / ns);
        }
    }
    __m128 sum = _mm_add_ps(_mm_add_ps(v0, v1), _mm_add_ps(v2, v3));
    sum = _mm_add_ps(sum, _mm_add_ps(_mm_add_ps(v4, v5), _mm_add_ps(v6, v7)));
    volatile float sink = _mm_cvtss_f32(sum);
    (void)sink;
    return medianOf(samples);
}
#endif

SimdInference inferCpuSimd(double inferredClockGHz) {
    SimdInference res;
#if HELLO_SPECS_X86_64
    res.hasSse2    = safeProbeInstruction(probeSse2);
    res.hasAvx     = safeProbeInstruction(probeAvx);
    res.hasAvx2Fma = safeProbeInstruction(probeAvx2Fma);
    res.hasAvx512  = safeProbeInstruction(probeAvx512);

    if (res.hasAvx512) {
        res.maxVectorBits = 512;
        res.lanesFloat32 = 16;
        res.widestIsaName = "AVX-512 (512-bit / 16× FP32)";
        res.singleCoreGFlops = benchAvx2FmaGFlops();
    } else if (res.hasAvx2Fma) {
        res.maxVectorBits = 256;
        res.lanesFloat32 = 8;
        res.widestIsaName = "AVX2 + FMA (256-bit / 8× FP32)";
        res.singleCoreGFlops = benchAvx2FmaGFlops();
    } else if (res.hasSse2) {
        res.maxVectorBits = 128;
        res.lanesFloat32 = 4;
        res.widestIsaName = "SSE2 (128-bit / 4× FP32)";
        res.singleCoreGFlops = benchSse2GFlops();
    }

    if (inferredClockGHz > 0.2 && res.lanesFloat32 > 0 && res.singleCoreGFlops > 0.0) {
        double opsPerUnitPerSec = inferredClockGHz * 2.0 * static_cast<double>(res.lanesFloat32);
        res.estimatedFmaUnitsPerCore = std::max(1, static_cast<int>(std::lround(res.singleCoreGFlops / opsPerUnitPerSec)));
    }
#else
    (void)inferredClockGHz;
#endif
    return res;
}

// --- 5. Banda de RAM (GB/s) via STREAM copy multi-thread (buffer 64 MiB >> L3) ---
double inferRamBandwidthGBs(int threadsToUse) {
    using Clock = std::chrono::steady_clock;
    constexpr size_t arrayBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB por array (128 MiB trafego)
    constexpr size_t numDoubles = arrayBytes / sizeof(double);

    std::vector<double> src(numDoubles, 1.234567);
    std::vector<double> dst(numDoubles, 0.0);

    int tCount = std::clamp(threadsToUse, 1, 16);
    std::vector<double> samplesGBs;

    for (int run = 0; run < 6; ++run) {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(tCount));
        size_t chunk = numDoubles / static_cast<size_t>(tCount);

        auto t0 = Clock::now();
        for (int t = 0; t < tCount; ++t) {
            size_t begin = static_cast<size_t>(t) * chunk;
            size_t end = (t + 1 == tCount) ? numDoubles : begin + chunk;
            pool.emplace_back([&, begin, end]() {
                std::memcpy(dst.data() + begin, src.data() + begin, (end - begin) * sizeof(double));
            });
        }
        for (auto& th : pool) th.join();
        double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();

        if (run >= 1 && ns > 0.0) {
            // Leitura (64 MiB) + Escrita (64 MiB) = 128 MiB de trafego de memoria
            samplesGBs.push_back((2.0 * static_cast<double>(arrayBytes)) / ns);
        }
    }

    volatile double sink = dst[numDoubles / 2];
    (void)sink;
    return medianOf(samplesGBs);
}

} // namespace

int main() {
    try {
        // 1. Instancia Vulkan
        uint32_t instanceVersion = VK_API_VERSION_1_0;
        if (vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion") != nullptr) {
            instanceVersion = vk::enumerateInstanceVersion();
        }
        const uint32_t requestedApi = std::min(instanceVersion, static_cast<uint32_t>(VK_API_VERSION_1_4));

        std::vector<const char*> enabledExtensions;
        vk::InstanceCreateFlags instanceFlags{};
        for (const auto& ext : vk::enumerateInstanceExtensionProperties()) {
            if (std::string(ext.extensionName.data()) == VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) {
                enabledExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
                instanceFlags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
                break;
            }
        }

        vk::ApplicationInfo appInfo(
            "hello-specs",
            VK_MAKE_VERSION(2, 0, 0),
            "NoEngine",
            VK_MAKE_VERSION(2, 0, 0),
            requestedApi
        );

        vk::InstanceCreateInfo createInfo(
            instanceFlags,
            &appInfo,
            0, nullptr,
            static_cast<uint32_t>(enabledExtensions.size()),
            enabledExtensions.empty() ? nullptr : enabledExtensions.data()
        );

        vk::Instance instance = vk::createInstance(createInfo);
        std::vector<vk::PhysicalDevice> devices = instance.enumeratePhysicalDevices();

        std::cout << "╔" << repeatStr("═", 96) << "╗\n";
        std::cout << "║ " << padRight("HELLO-SPECS — Hardware via Vulkan (Direto) + Inferência Indireta (Microbenchmarks)", 94) << " ║\n";
        std::cout << "║ " << padRight("Instância Vulkan: " + formatVersion(instanceVersion) +
                                       "  |  Dispositivos Físicos: " + std::to_string(devices.size()) +
                                       "  |  Sem CPUID / /proc / sysfs", 94) << " ║\n";
        std::cout << "╚" << repeatStr("═", 96) << "╝\n";

        if (devices.empty()) {
            std::cout << "\nNenhum dispositivo físico compatível com Vulkan foi encontrado.\n";
            instance.destroy();
            return 1;
        }

        std::vector<VulkanDeviceReport> reports;
        reports.reserve(devices.size());
        vk::DeviceSize maxHostHeapSeen = 0;

        for (const auto& dev : devices) {
            VulkanDeviceReport rep = inspectPhysicalDevice(dev, requestedApi);
            rep.bw = benchmarkVulkanBandwidth(dev, rep.props);
            maxHostHeapSeen = std::max(maxHostHeapSeen, rep.totalHostHeapBytes);
            reports.push_back(std::move(rep));
        }

        // Executa microbenchmarks de inferencia indireta da CPU/RAM (fora do Vulkan)
        const double cpuClockGHz = inferCpuClockGHz();
        const CacheInference cacheInfo = inferCpuCaches();
        const SimdInference simdInfo = inferCpuSimd(cpuClockGHz);
        const CoreInference coreInfo = inferCpuCores(simdInfo.hasAvx2Fma);
        const double ramBwGBs = inferRamBandwidthGBs(coreInfo.inferredPhysicalCores);

        // ====================================================================
        // SECAO 1: GPU(s) — Vulkan Direto + Inferencia Indireta GPU
        // ====================================================================
        for (size_t idx = 0; idx < reports.size(); ++idx) {
            const auto& r = reports[idx];

            printSectionTitle(std::cout,
                "1." + std::to_string(idx + 1) + "  GPU #" + std::to_string(idx) +
                " — " + std::string(r.props.deviceName.data()));

            std::string driverSummary = formatDriverVersion(r.props.vendorID, r.props.driverVersion);
            if (r.hasDriverProps) {
                const auto& cv = r.driverProps.conformanceVersion;
                std::ostringstream oss;
                oss << r.driverProps.driverName.data() << " (" << r.driverProps.driverInfo.data()
                    << ", CTS " << static_cast<int>(cv.major) << "." << static_cast<int>(cv.minor)
                    << "." << static_cast<int>(cv.subminor) << "." << static_cast<int>(cv.patch) << ")";
                driverSummary = oss.str();
            }

            std::string vramSummary = formatBytes(r.totalDeviceLocalBytes);
            if (r.props.deviceType == vk::PhysicalDeviceType::eIntegratedGpu) {
                vramSummary += " [DEVICE_LOCAL — compartilhada com RAM em iGPU]";
            } else if (r.props.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
                vramSummary += " [DEVICE_LOCAL — VRAM dedicada]";
            }

            std::string vramSpeedStr = "N/D";
            if (r.bw.vramOk) {
                vramSpeedStr = "~" + formatDouble(r.bw.vramBandwidthGBs, 2) +
                               " GB/s (cópia DEVICE_LOCAL " + formatBytes(r.bw.vramBufferBytes) + ")";
            }

            std::string hostTransferStr = "N/D";
            if (r.bw.hostToDevOk && r.bw.devToHostOk) {
                hostTransferStr = "H→D: " + formatDouble(r.bw.hostToDevGBs, 2) +
                                  " GB/s | D→H: " + formatDouble(r.bw.devToHostGBs, 2) + " GB/s";
            }

            std::string simdGpu = "N/D";
            if (r.hasSubgroupProps) {
                std::ostringstream oss;
                oss << "Subgroup/Wave = " << r.subgroupProps.subgroupSize << " lanes";
                if (r.hasAmdShaderCore) {
                    uint32_t totalCUs = r.amdShaderCore.shaderEngineCount *
                                        r.amdShaderCore.shaderArraysPerEngineCount *
                                        r.amdShaderCore.computeUnitsPerShaderArray;
                    uint32_t activeCUs = r.hasAmdShaderCore2
                        ? r.amdShaderCore2.activeComputeUnitCount
                        : totalCUs;
                    uint32_t totalSimds = activeCUs * r.amdShaderCore.simdPerComputeUnit;
                    oss << "; " << activeCUs << " CUs ativos × "
                        << r.amdShaderCore.simdPerComputeUnit << " SIMDs/CU = "
                        << totalSimds << " unidades SIMD";
                } else if (r.hasNvShaderSm) {
                    oss << "; " << r.nvShaderSm.shaderSMCount << " SMs ("
                        << r.nvShaderSm.shaderWarpsPerSM << " warps/SM)";
                }
                simdGpu = oss.str();
            }

            std::string pciStr = "N/D";
            if (r.hasPciBusInfo) {
                std::ostringstream oss;
                oss << std::hex << std::setfill('0')
                    << std::setw(4) << r.pciBusInfo.pciDomain << ":"
                    << std::setw(2) << r.pciBusInfo.pciBus << ":"
                    << std::setw(2) << r.pciBusInfo.pciDevice << "."
                    << std::setw(1) << r.pciBusInfo.pciFunction;
                pciStr = oss.str();
            }

            std::string gpuTdpStr = "Não mensurável sem sensor físico";
            std::string gpuTdpOrigin = "Sem sensor (fora do Vulkan)";
            if (r.catalog.found) {
                gpuTdpStr = r.catalog.tdpCatalog + " [estimativa de catálogo]";
                gpuTdpOrigin = "Inferência indireta (lookup PCI ID)";
            }

            Table gpuTable;
            gpuTable.headers = {"Métrica (GPU)", "Valor Obtido", "Método / Origem"};
            gpuTable.widths  = {23, 40, 25};
            gpuTable.rows = {
                {"Modelo",
                 r.props.deviceName.data(),
                 "Vulkan (Direto)"},
                {"Tipo / Fabricante / PCI",
                 deviceTypeToString(r.props.deviceType) + " — " +
                 vendorNameFromId(r.props.vendorID) + " (" +
                 formatHex(r.props.vendorID) + ":" + formatHex(r.props.deviceID) + ") PCI " + pciStr,
                 "Vulkan (Direto + EXT_pci_bus)"},
                {"API Vulkan / Driver",
                 "Vulkan " + formatVersion(r.props.apiVersion) + " | " + driverSummary,
                 "Vulkan (Direto + KHR_driver)"},
                {"VRAM (Device-Local)",
                 vramSummary,
                 "Vulkan (Direto: MemoryProps2)"},
                {"Velocidade da VRAM",
                 vramSpeedStr,
                 "Inferência indireta (Vulkan: vkCmdCopyBuffer + Timestamp)"},
                {"Banda Host ↔ GPU",
                 hostTransferStr,
                 "Inferência indireta (Vulkan: cópia HOST↔DEVICE_LOCAL)"},
                {"Unidades SIMD / Cores GPU",
                 simdGpu,
                 "Vulkan (Direto: Subgroup + AMD_shader_core)"},
                {"Shared Memory (LDS)",
                 formatBytes(r.props.limits.maxComputeSharedMemorySize) + " por Workgroup",
                 "Vulkan (Direto: limits)"},
                {"Energia Máxima (Watts)",
                 gpuTdpStr,
                 gpuTdpOrigin}
            };
            gpuTable.print(std::cout);

            // Tabela de Heaps Vulkan
            std::cout << "\n  [Heaps de Memória Vulkan — GPU #" << idx << "]\n";
            Table heapTable;
            heapTable.headers = {"Heap", "Classificação", "Tamanho Total", "Orçamento (Budget)", "Uso Atual"};
            heapTable.widths  = {6, 26, 20, 18, 12};
            for (const auto& h : r.heaps) {
                heapTable.rows.push_back({
                    "#" + std::to_string(h.index),
                    h.deviceLocal ? "DEVICE_LOCAL (VRAM / GPU)" : "HOST (RAM compartilhada)",
                    formatBytes(h.size),
                    h.hasBudget ? formatBytes(h.budget) : "N/D",
                    h.hasBudget ? formatBytes(h.usage)  : "N/D"
                });
            }
            heapTable.print(std::cout);

            // Tabela de Filas e Arquitetura Compute Vulkan
            std::cout << "\n  [Filas de Execução & Arquitetura Compute — GPU #" << idx << "]\n";
            Table archTable;
            archTable.headers = {"Propriedade Vulkan", "Valor"};
            archTable.widths  = {42, 49};
            const auto& lim = r.props.limits;
            archTable.rows.push_back({
                "Max WorkGroup Invocations / Size (X×Y×Z)",
                std::to_string(lim.maxComputeWorkGroupInvocations) + " threads | " +
                std::to_string(lim.maxComputeWorkGroupSize[0]) + "×" +
                std::to_string(lim.maxComputeWorkGroupSize[1]) + "×" +
                std::to_string(lim.maxComputeWorkGroupSize[2])
            });
            archTable.rows.push_back({
                "Timestamp Period (resolução do contador)",
                formatDouble(static_cast<double>(lim.timestampPeriod), 3) + " ns/tick"
            });
            if (r.hasAmdShaderCore) {
                const auto& sc = r.amdShaderCore;
                uint32_t totalCUs = sc.shaderEngineCount * sc.shaderArraysPerEngineCount * sc.computeUnitsPerShaderArray;
                archTable.rows.push_back({
                    "AMD Shader Cores (SE × SA × CU / SIMDs)",
                    std::to_string(sc.shaderEngineCount) + " SE × " +
                    std::to_string(sc.shaderArraysPerEngineCount) + " SA × " +
                    std::to_string(sc.computeUnitsPerShaderArray) + " CUs (" +
                    std::to_string(totalCUs) + " CUs) | " +
                    std::to_string(sc.simdPerComputeUnit) + " SIMDs/CU | " +
                    std::to_string(sc.wavefrontsPerSimd) + " waves/SIMD"
                });
                archTable.rows.push_back({
                    "AMD Registradores por SIMD (SGPRs / VGPRs)",
                    std::to_string(sc.sgprsPerSimd) + " SGPRs | " +
                    std::to_string(sc.vgprsPerSimd) + " VGPRs"
                });
            }
            for (size_t q = 0; q < r.queueFamilies.size(); ++q) {
                archTable.rows.push_back({
                    "Queue Family #" + std::to_string(q) + " (" + std::to_string(r.queueFamilies[q].queueCount) + " fila(s))",
                    queueFlagsToString(r.queueFamilies[q].queueFlags)
                });
            }
            archTable.rows.push_back({
                "Extensões Vulkan Suportadas",
                std::to_string(r.extensionCount) + " extensões"
            });
            archTable.print(std::cout);
        }

        // ====================================================================
        // SECAO 2: CPU & RAM — Inferencia Indireta (Fora do Vulkan)
        // ====================================================================
        printSectionTitle(std::cout, "2.  CPU & RAM — Métricas Completadas por Inferência Indireta (Fora do Vulkan)");

        std::string cpuModelInferred = "Não determinável por benchmark (sem CPUID/SO)";
        std::string cpuModelMethod   = "Fora do Vulkan (indeterminável)";
        for (const auto& r : reports) {
            if (r.props.deviceType == vk::PhysicalDeviceType::eIntegratedGpu && r.catalog.found) {
                cpuModelInferred = r.catalog.apuCpuHint + " [inferido via iGPU PCI ID " +
                                   formatHex(r.props.vendorID) + ":" + formatHex(r.props.deviceID) + "]";
                cpuModelMethod   = "Inferência indireta (lookup PCI ID da iGPU)";
                break;
            }
        }

        std::string cacheSummary;
        {
            std::ostringstream oss;
            oss << "L1d ≈ " << (cacheInfo.inferredL1dBytes ? formatBytes(cacheInfo.inferredL1dBytes) : "N/D")
                << " (" << formatDouble(cacheInfo.l1LatencyNs, 2) << " ns) | "
                << "L2 ≈ " << (cacheInfo.inferredL2Bytes ? formatBytes(cacheInfo.inferredL2Bytes) : "N/D")
                << " (" << formatDouble(cacheInfo.l2LatencyNs, 2) << " ns) | "
                << "L3 ≈ " << (cacheInfo.inferredL3Bytes ? formatBytes(cacheInfo.inferredL3Bytes) : "N/D")
                << " (" << formatDouble(cacheInfo.l3LatencyNs, 2) << " ns) | "
                << "RAM ≈ " << formatDouble(cacheInfo.ramLatencyNs, 1) << " ns";
            cacheSummary = oss.str();
        }

        std::string simdCpuSummary;
        {
            std::ostringstream oss;
            oss << simdInfo.widestIsaName << "; pico 1-core: "
                << formatDouble(simdInfo.singleCoreGFlops, 1) << " GFLOP/s → ≈ "
                << simdInfo.estimatedFmaUnitsPerCore << " unid. FMA de "
                << simdInfo.maxVectorBits << " bits/núcleo";
            simdCpuSummary = oss.str();
        }

        std::string cpuTdpInferred = "Impossível medir sem sensor físico (sem RAPL/hwmon)";
        std::string cpuTdpMethod   = "Fora do Vulkan (limitação física)";
        for (const auto& r : reports) {
            if (r.props.deviceType == vk::PhysicalDeviceType::eIntegratedGpu && r.catalog.found) {
                cpuTdpInferred = r.catalog.tdpCatalog + " [catálogo; sem medição elétrica real]";
                cpuTdpMethod   = "Inferência indireta (lookup PCI ID da APU)";
                break;
            }
        }

        Table cpuTable;
        cpuTable.headers = {"Métrica (CPU / RAM)", "Valor Estimado (Inferência Indireta)", "Técnica Usada (Fora do Vulkan)"};
        cpuTable.widths  = {23, 40, 25};
        cpuTable.rows = {
            {"Modelo / Família CPU",
             cpuModelInferred,
             cpuModelMethod},
            {"RAM Exposta (Heap)",
             formatBytes(maxHostHeapSeen) + " (janela HOST Vulkan; RAM física total requer SO)",
             "Vulkan (parcial) — não mede RAM física"},
            {"Velocidade da RAM",
             "~" + formatDouble(ramBwGBs, 2) + " GB/s efetivos (STREAM copy 64 MiB, " +
             std::to_string(coreInfo.inferredPhysicalCores) + " threads)",
             "Inferência indireta (STREAM copy fora do Vulkan)"},
            {"Clock da CPU (GHz)",
             "~" + formatDouble(cpuClockGHz, 2) + " GHz (boost sob carga 1-thread)",
             "Inferência indireta (cadeia serial ADD 1-ciclo)"},
            {"Cache CPU (L1/L2/L3)",
             cacheSummary,
             "Inferência indireta (Pointer Chasing 4 KiB–32 MiB)"},
            {"Número de Cores CPU",
             "≈ " + std::to_string(coreInfo.inferredPhysicalCores) + " núcleos físicos / ≈ " +
             std::to_string(coreInfo.inferredLogicalThreads) + " threads lógicos (SMT)",
             "Inferência indireta (curva de speedup 1–16 threads)"},
            {"Unidades FP SIMD CPU",
             simdCpuSummary,
             "Inferência indireta (sondagem SIGILL + Roofline FMA)"},
            {"Energia Máxima (Watts)",
             cpuTdpInferred,
             cpuTdpMethod}
        };
        cpuTable.print(std::cout);

        // ====================================================================
        // SECAO 3: Curvas Experimentais (Pointer Chasing & Escalabilidade)
        // ====================================================================
        printSectionTitle(std::cout, "3.  DADOS EXPERIMENTAIS DAS INFERÊNCIAS INDIRETAS (FORA DO VULKAN)");

        std::cout << "\n  [3.1 Pointer Chasing — Latência por Acesso vs. Tamanho do Buffer (Detecção de Caches)]\n";
        Table cacheTable;
        cacheTable.headers = {"Tamanho do Buffer", "Latência Média", "Região / Nível Estimado"};
        cacheTable.widths  = {24, 22, 42};
        for (const auto& s : cacheInfo.samples) {
            std::string region;
            if (cacheInfo.inferredL1dBytes && s.sizeBytes <= cacheInfo.inferredL1dBytes) {
                region = "Dentro da Cache L1d (por núcleo)";
            } else if (cacheInfo.inferredL2Bytes && s.sizeBytes <= cacheInfo.inferredL2Bytes) {
                region = "Dentro da Cache L2 (por núcleo)";
            } else if (cacheInfo.inferredL3Bytes && s.sizeBytes <= cacheInfo.inferredL3Bytes) {
                region = "Dentro da Cache L3 (compartilhada)";
            } else {
                region = "Memória Principal (RAM)";
            }
            cacheTable.rows.push_back({
                formatBytes(s.sizeBytes),
                formatDouble(s.latencyNs, 2) + " ns/acesso",
                region
            });
        }
        cacheTable.print(std::cout);

        std::cout << "\n  [3.2 Escalabilidade Multi-Thread — Duplo Kernel: SIMD Saturado (Físicos) vs Escalar (SMT)]\n";
        Table coreTable;
        coreTable.headers = {"Threads", "SIMD FMA (Speedup)", "Escalar (Speedup)", "Interpretação"};
        coreTable.widths  = {9, 23, 22, 31};
        for (const auto& s : coreInfo.samples) {
            std::string note;
            if (s.threads <= coreInfo.inferredPhysicalCores) {
                note = "Núcleos físicos (SIMD escala)";
            } else if (s.threads <= coreInfo.inferredLogicalThreads) {
                note = "SMT (SIMD satura; escalar sobe)";
            } else {
                note = "Saturação / contenção de SO";
            }
            coreTable.rows.push_back({
                std::to_string(s.threads),
                formatDouble(s.simdGFlops, 1) + " GF/s (" + formatDouble(s.simdSpeedup, 2) + "×)",
                formatDouble(s.scalarGOps, 1) + " GO/s (" + formatDouble(s.scalarSpeedup, 2) + "×)",
                note
            });
        }
        coreTable.print(std::cout);

        std::cout << "\n  [3.3 Sondagem de Extensões SIMD x86_64 via SIGILL (sem CPUID)]\n";
        Table simdTable;
        simdTable.headers = {"Extensão SIMD", "Largura Vetorial", "Suportada? (Teste SIGILL)"};
        simdTable.widths  = {28, 28, 32};
        simdTable.rows = {
            {"SSE2",       "128 bits (4 × float32)",  simdInfo.hasSse2    ? "SIM (executou sem SIGILL)" : "NÃO (disparou SIGILL)"},
            {"AVX",        "256 bits (8 × float32)",  simdInfo.hasAvx     ? "SIM (executou sem SIGILL)" : "NÃO (disparou SIGILL)"},
            {"AVX2 + FMA", "256 bits (8 × float32)",  simdInfo.hasAvx2Fma ? "SIM (executou sem SIGILL)" : "NÃO (disparou SIGILL)"},
            {"AVX-512F",   "512 bits (16 × float32)", simdInfo.hasAvx512  ? "SIM (executou sem SIGILL)" : "NÃO (disparou SIGILL)"}
        };
        simdTable.print(std::cout);

        instance.destroy();
        return 0;
    } catch (const vk::SystemError& err) {
        std::cerr << "Erro Vulkan: " << err.what() << "\n";
        return 1;
    } catch (const std::exception& err) {
        std::cerr << "Erro: " << err.what() << "\n";
        return 1;
    }
}
