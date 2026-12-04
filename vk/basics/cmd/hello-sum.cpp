#include <vulkan/vulkan.hpp>
#include <iostream>
#include <vector>
#include <cstring>

// Compute shader em GLSL (#version 450) compilado para SPIR-V:
// layout(local_size_x = 4) in;
// layout(std430, set = 0, binding = 0) buffer Data { float values[]; };
// void main() {
//     uint idx = gl_GlobalInvocationID.x;
//     values[idx] += 2.0;
// }
static const uint32_t sumComputeShaderSpirv[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x00000021,
    0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000005, 0x00000004, 0x6e69616d,
    0x00000000, 0x0000000b, 0x00060010, 0x00000004,
    0x00000011, 0x00000004, 0x00000001, 0x00000001,
    0x00030003, 0x00000002, 0x000001c2, 0x000a0004,
    0x475f4c47, 0x4c474f4f, 0x70635f45, 0x74735f70,
    0x5f656c79, 0x656e696c, 0x7269645f, 0x69746365,
    0x00006576, 0x00080004, 0x475f4c47, 0x4c474f4f,
    0x6e695f45, 0x64756c63, 0x69645f65, 0x74636572,
    0x00657669, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00030005, 0x00000008, 0x00786469,
    0x00080005, 0x0000000b, 0x475f6c67, 0x61626f6c,
    0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044,
    0x00040005, 0x00000012, 0x61746144, 0x00000000,
    0x00050006, 0x00000012, 0x00000000, 0x756c6176,
    0x00007365, 0x00030005, 0x00000014, 0x00000000,
    0x00040047, 0x0000000b, 0x0000000b, 0x0000001c,
    0x00040047, 0x00000011, 0x00000006, 0x00000004,
    0x00030047, 0x00000012, 0x00000003, 0x00050048,
    0x00000012, 0x00000000, 0x00000023, 0x00000000,
    0x00040047, 0x00000014, 0x00000021, 0x00000000,
    0x00040047, 0x00000014, 0x00000022, 0x00000000,
    0x00040047, 0x00000020, 0x0000000b, 0x00000019,
    0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00040015, 0x00000006, 0x00000020,
    0x00000000, 0x00040020, 0x00000007, 0x00000007,
    0x00000006, 0x00040017, 0x00000009, 0x00000006,
    0x00000003, 0x00040020, 0x0000000a, 0x00000001,
    0x00000009, 0x0004003b, 0x0000000a, 0x0000000b,
    0x00000001, 0x0004002b, 0x00000006, 0x0000000c,
    0x00000000, 0x00040020, 0x0000000d, 0x00000001,
    0x00000006, 0x00030016, 0x00000010, 0x00000020,
    0x0003001d, 0x00000011, 0x00000010, 0x0003001e,
    0x00000012, 0x00000011, 0x00040020, 0x00000013,
    0x00000002, 0x00000012, 0x0004003b, 0x00000013,
    0x00000014, 0x00000002, 0x00040015, 0x00000015,
    0x00000020, 0x00000001, 0x0004002b, 0x00000015,
    0x00000016, 0x00000000, 0x0004002b, 0x00000010,
    0x00000018, 0x40000000, 0x00040020, 0x00000019,
    0x00000002, 0x00000010, 0x0004002b, 0x00000006,
    0x0000001e, 0x00000004, 0x0004002b, 0x00000006,
    0x0000001f, 0x00000001, 0x0006002c, 0x00000009,
    0x00000020, 0x0000001e, 0x0000001f, 0x0000001f,
    0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003b,
    0x00000007, 0x00000008, 0x00000007, 0x00050041,
    0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c,
    0x0004003d, 0x00000006, 0x0000000f, 0x0000000e,
    0x0003003e, 0x00000008, 0x0000000f, 0x0004003d,
    0x00000006, 0x00000017, 0x00000008, 0x00060041,
    0x00000019, 0x0000001a, 0x00000014, 0x00000016,
    0x00000017, 0x0004003d, 0x00000010, 0x0000001b,
    0x0000001a, 0x00050081, 0x00000010, 0x0000001c,
    0x0000001b, 0x00000018, 0x00060041, 0x00000019,
    0x0000001d, 0x00000014, 0x00000016, 0x00000017,
    0x0003003e, 0x0000001d, 0x0000001c, 0x000100fd,
    0x00010038
};

static uint32_t findMemoryType(vk::PhysicalDevice physicalDevice, uint32_t typeFilter, vk::MemoryPropertyFlags properties) {
    vk::PhysicalDeviceMemoryProperties memProperties = physicalDevice.getMemoryProperties();
    for (uint32_t i = 0; i < memProperties.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    throw std::runtime_error("Falha ao encontrar tipo de memoria adequado!");
}

static void printBuffer(const char* label, const float* data, size_t count) {
    std::cout << label << ": [ ";
    for (size_t i = 0; i < count; ++i) {
        std::cout << data[i] << (i + 1 < count ? ", " : " ");
    }
    std::cout << "]\n";
}

int main() {
    try {
        // 1. Criar Instancia Vulkan (com suporte a MoltenVK/Portability se disponivel)
        vk::ApplicationInfo appInfo("HelloSum", 1, "NoEngine", 1, VK_API_VERSION_1_0);

        vk::Instance instance;
        try {
            std::vector<const char*> extensions = {
                VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
            };
            vk::InstanceCreateInfo createInfo(
                vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR,
                &appInfo,
                0, nullptr,
                static_cast<uint32_t>(extensions.size()), extensions.data()
            );
            instance = vk::createInstance(createInfo);
        } catch (const vk::ExtensionNotPresentError&) {
            vk::InstanceCreateInfo createInfo({}, &appInfo);
            instance = vk::createInstance(createInfo);
        }

        // 2. Selecionar GPU (PhysicalDevice) e fila de Compute
        std::vector<vk::PhysicalDevice> devices = instance.enumeratePhysicalDevices();
        if (devices.empty()) {
            throw std::runtime_error("Nenhuma GPU com suporte a Vulkan encontrada!");
        }
        vk::PhysicalDevice physicalDevice = devices[0];
        std::cout << "Usando GPU: " << physicalDevice.getProperties().deviceName << "\n";

        auto queueFamilies = physicalDevice.getQueueFamilyProperties();
        uint32_t computeQueueFamilyIndex = UINT32_MAX;
        for (uint32_t i = 0; i < queueFamilies.size(); ++i) {
            if (queueFamilies[i].queueFlags & vk::QueueFlagBits::eCompute) {
                computeQueueFamilyIndex = i;
                break;
            }
        }
        if (computeQueueFamilyIndex == UINT32_MAX) {
            throw std::runtime_error("Nenhuma fila de compute encontrada!");
        }

        // 3. Criar Logical Device e obter a Queue
        float queuePriority = 1.0f;
        vk::DeviceQueueCreateInfo queueCreateInfo({}, computeQueueFamilyIndex, 1, &queuePriority);
        vk::DeviceCreateInfo deviceCreateInfo({}, 1, &queueCreateInfo);
        vk::Device device = physicalDevice.createDevice(deviceCreateInfo);
        vk::Queue queue = device.getQueue(computeQueueFamilyIndex, 0);

        // 4. Criar um Buffer de 4 floats (visivel na CPU e acessivel pela GPU)
        constexpr size_t kNumFloats = 4;
        constexpr vk::DeviceSize kBufferSize = kNumFloats * sizeof(float);

        vk::BufferCreateInfo bufferInfo({}, kBufferSize, vk::BufferUsageFlagBits::eStorageBuffer, vk::SharingMode::eExclusive);
        vk::Buffer buffer = device.createBuffer(bufferInfo);

        vk::MemoryRequirements memReqs = device.getBufferMemoryRequirements(buffer);
        uint32_t memTypeIndex = findMemoryType(
            physicalDevice,
            memReqs.memoryTypeBits,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
        );

        vk::MemoryAllocateInfo allocInfo(memReqs.size, memTypeIndex);
        vk::DeviceMemory bufferMemory = device.allocateMemory(allocInfo);
        device.bindBufferMemory(buffer, bufferMemory, 0);

        // 5. Inicializar o buffer e somar 2.0 na CPU
        float* mappedData = static_cast<float*>(device.mapMemory(bufferMemory, 0, kBufferSize));
        mappedData[0] = 1.0f;
        mappedData[1] = 2.0f;
        mappedData[2] = 3.0f;
        mappedData[3] = 4.0f;
        printBuffer("Valores iniciais      ", mappedData, kNumFloats);

        for (size_t i = 0; i < kNumFloats; ++i) {
            mappedData[i] += 2.0f;
        }
        printBuffer("Apos somar 2.0 na CPU ", mappedData, kNumFloats);
        device.unmapMemory(bufferMemory);

        // 6. Configurar Descriptor Set e Pipeline de Compute para somar 2.0 na GPU
        vk::ShaderModuleCreateInfo shaderModuleInfo({}, sizeof(sumComputeShaderSpirv), sumComputeShaderSpirv);
        vk::ShaderModule shaderModule = device.createShaderModule(shaderModuleInfo);

        vk::DescriptorSetLayoutBinding binding(0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute);
        vk::DescriptorSetLayoutCreateInfo layoutInfo({}, 1, &binding);
        vk::DescriptorSetLayout descriptorSetLayout = device.createDescriptorSetLayout(layoutInfo);

        vk::PipelineLayoutCreateInfo pipelineLayoutInfo({}, 1, &descriptorSetLayout);
        vk::PipelineLayout pipelineLayout = device.createPipelineLayout(pipelineLayoutInfo);

        vk::PipelineShaderStageCreateInfo stageInfo({}, vk::ShaderStageFlagBits::eCompute, shaderModule, "main");
        vk::ComputePipelineCreateInfo pipelineInfo({}, stageInfo, pipelineLayout);
        vk::Pipeline pipeline = device.createComputePipeline(nullptr, pipelineInfo).value;

        vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, 1);
        vk::DescriptorPoolCreateInfo poolInfo({}, 1, 1, &poolSize);
        vk::DescriptorPool descriptorPool = device.createDescriptorPool(poolInfo);

        vk::DescriptorSetAllocateInfo dsAllocInfo(descriptorPool, 1, &descriptorSetLayout);
        vk::DescriptorSet descriptorSet = device.allocateDescriptorSets(dsAllocInfo)[0];

        vk::DescriptorBufferInfo descBufferInfo(buffer, 0, kBufferSize);
        vk::WriteDescriptorSet writeDs(descriptorSet, 0, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &descBufferInfo);
        device.updateDescriptorSets(1, &writeDs, 0, nullptr);

        // 7. Gravar e submeter o Command Buffer para execucao na GPU
        vk::CommandPoolCreateInfo cmdPoolInfo({}, computeQueueFamilyIndex);
        vk::CommandPool commandPool = device.createCommandPool(cmdPoolInfo);

        vk::CommandBufferAllocateInfo cmdAllocInfo(commandPool, vk::CommandBufferLevel::ePrimary, 1);
        vk::CommandBuffer commandBuffer = device.allocateCommandBuffers(cmdAllocInfo)[0];

        vk::CommandBufferBeginInfo beginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
        commandBuffer.begin(beginInfo);
        commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
        commandBuffer.dispatch(1, 1, 1); // 1 workgroup de 4 threads (local_size_x = 4)
        commandBuffer.end();

        vk::Fence fence = device.createFence({});
        vk::SubmitInfo submitInfo(0, nullptr, nullptr, 1, &commandBuffer);
        queue.submit(submitInfo, fence);
        (void)device.waitForFences(1, &fence, VK_TRUE, UINT64_MAX);

        // 8. Ler resultado apos a execucao na GPU
        mappedData = static_cast<float*>(device.mapMemory(bufferMemory, 0, kBufferSize));
        printBuffer("Apos somar 2.0 na GPU ", mappedData, kNumFloats);
        device.unmapMemory(bufferMemory);

        // 9. Limpeza dos recursos Vulkan
        device.destroyFence(fence);
        device.destroyCommandPool(commandPool);
        device.destroyDescriptorPool(descriptorPool);
        device.destroyPipeline(pipeline);
        device.destroyPipelineLayout(pipelineLayout);
        device.destroyDescriptorSetLayout(descriptorSetLayout);
        device.destroyShaderModule(shaderModule);
        device.freeMemory(bufferMemory);
        device.destroyBuffer(buffer);
        device.destroy();
        instance.destroy();

    } catch (const std::exception& err) {
        std::cerr << "Erro Vulkan: " << err.what() << "\n";
        return 1;
    }

    return 0;
}
