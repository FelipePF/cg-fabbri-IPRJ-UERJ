// hello-triangle.cpp
// Renderiza em Vulkan com efeito de VIDRO FOSCO (desfoque Gaussiano em 2 passes):
//   - Passe 1 (offscreen): desenha o fundo e a letra "F" em wireframe limpo (10 vertices e 10 arestas)
//     em uma textura intermediaria (bgTex).
//   - Passe 2 (tela/saida):
//       1) Copia bgTex nitida para a tela (a parte da letra "F" fora do triangulo permanece 100% nitida).
//       2) Desenha o triangulo RGB na frente com shader de desfoque Gaussiano 11x11 sobre bgTex e baixa
//          opacidade (alpha = 0.22), revelando a letra "F" desfocada atraves do triangulo.
//       3) Desenha as arestas wireframe RGB ao redor do triangulo.
//
// Compilacao (Linux com SDL3 e Vulkan):
//   g++ -std=c++17 -Wall -Wextra -pedantic vk/basics/cmd/hello-triangle.cpp -lSDL3 -lvulkan -o hello-triangle
//
// Execucao:
//   ./hello-triangle                       (abre janela interativa; ESC/Q ou fechar para sair)
//   ./hello-triangle --validate            (ativa VK_LAYER_KHRONOS_validation se disponivel)
//   ./hello-triangle --screenshot out.ppm  (renderiza 1 quadro offscreen em Vulkan e salva PPM)

#include <vulkan/vulkan.hpp>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kInitialWidth = 800;
constexpr uint32_t kInitialHeight = 600;
constexpr int kMaxFramesInFlight = 2;

// ============================================================================
// Shaders GLSL (#version 450) compilados para SPIR-V com glslc
// ============================================================================

// Vertex shader da cena (letra F e triangulo):
//   #version 450
//   layout(location = 0) in vec3 inPosition;
//   layout(location = 1) in vec4 inColor;
//   layout(push_constant) uniform PushConstants {
//       float aspect;
//       float width;
//       float height;
//   } pc;
//   layout(location = 0) out vec4 fragColor;
//   void main() {
//       vec2 pos = inPosition.xy;
//       if (pc.aspect >= 1.0) {
//           pos.x /= pc.aspect;
//       } else {
//           pos.y *= pc.aspect;
//       }
//       gl_Position = vec4(pos, inPosition.z, 1.0);
//       fragColor = inColor;
//   }
static const uint32_t kVertShaderSpirv[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x00000040,
    0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d,
    0x00000000, 0x0000000c, 0x00000031, 0x0000003c,
    0x0000003e, 0x00030003, 0x00000002, 0x000001c2,
    0x000a0004, 0x475f4c47, 0x4c474f4f, 0x70635f45,
    0x74735f70, 0x5f656c79, 0x656e696c, 0x7269645f,
    0x69746365, 0x00006576, 0x00080004, 0x475f4c47,
    0x4c474f4f, 0x6e695f45, 0x64756c63, 0x69645f65,
    0x74636572, 0x00657669, 0x00040005, 0x00000004,
    0x6e69616d, 0x00000000, 0x00030005, 0x00000009,
    0x00736f70, 0x00050005, 0x0000000c, 0x6f506e69,
    0x69746973, 0x00006e6f, 0x00060005, 0x0000000f,
    0x68737550, 0x736e6f43, 0x746e6174, 0x00000073,
    0x00050006, 0x0000000f, 0x00000000, 0x65707361,
    0x00007463, 0x00050006, 0x0000000f, 0x00000001,
    0x74646977, 0x00000068, 0x00050006, 0x0000000f,
    0x00000002, 0x67696568, 0x00007468, 0x00030005,
    0x00000011, 0x00006370, 0x00060005, 0x0000002f,
    0x505f6c67, 0x65567265, 0x78657472, 0x00000000,
    0x00060006, 0x0000002f, 0x00000000, 0x505f6c67,
    0x7469736f, 0x006e6f69, 0x00070006, 0x0000002f,
    0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953,
    0x00000000, 0x00070006, 0x0000002f, 0x00000002,
    0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e,
    0x00070006, 0x0000002f, 0x00000003, 0x435f6c67,
    0x446c6c75, 0x61747369, 0x0065636e, 0x00030005,
    0x00000031, 0x00000000, 0x00050005, 0x0000003c,
    0x67617266, 0x6f6c6f43, 0x00000072, 0x00040005,
    0x0000003e, 0x6f436e69, 0x00726f6c, 0x00040047,
    0x0000000c, 0x0000001e, 0x00000000, 0x00030047,
    0x0000000f, 0x00000002, 0x00050048, 0x0000000f,
    0x00000000, 0x00000023, 0x00000000, 0x00050048,
    0x0000000f, 0x00000001, 0x00000023, 0x00000004,
    0x00050048, 0x0000000f, 0x00000002, 0x00000023,
    0x00000008, 0x00030047, 0x0000002f, 0x00000002,
    0x00050048, 0x0000002f, 0x00000000, 0x0000000b,
    0x00000000, 0x00050048, 0x0000002f, 0x00000001,
    0x0000000b, 0x00000001, 0x00050048, 0x0000002f,
    0x00000002, 0x0000000b, 0x00000003, 0x00050048,
    0x0000002f, 0x00000003, 0x0000000b, 0x00000004,
    0x00040047, 0x0000003c, 0x0000001e, 0x00000000,
    0x00040047, 0x0000003e, 0x0000001e, 0x00000001,
    0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000002,
    0x00040020, 0x00000008, 0x00000007, 0x00000007,
    0x00040017, 0x0000000a, 0x00000006, 0x00000003,
    0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000001,
    0x0005001e, 0x0000000f, 0x00000006, 0x00000006,
    0x00000006, 0x00040020, 0x00000010, 0x00000009,
    0x0000000f, 0x0004003b, 0x00000010, 0x00000011,
    0x00000009, 0x00040015, 0x00000012, 0x00000020,
    0x00000001, 0x0004002b, 0x00000012, 0x00000013,
    0x00000000, 0x00040020, 0x00000014, 0x00000009,
    0x00000006, 0x0004002b, 0x00000006, 0x00000017,
    0x3f800000, 0x00020014, 0x00000018, 0x00040015,
    0x0000001e, 0x00000020, 0x00000000, 0x0004002b,
    0x0000001e, 0x0000001f, 0x00000000, 0x00040020,
    0x00000020, 0x00000007, 0x00000006, 0x0004002b,
    0x0000001e, 0x00000028, 0x00000001, 0x00040017,
    0x0000002d, 0x00000006, 0x00000004, 0x0004001c,
    0x0000002e, 0x00000006, 0x00000028, 0x0006001e,
    0x0000002f, 0x0000002d, 0x00000006, 0x0000002e,
    0x0000002e, 0x00040020, 0x00000030, 0x00000003,
    0x0000002f, 0x0004003b, 0x00000030, 0x00000031,
    0x00000003, 0x0004002b, 0x0000001e, 0x00000033,
    0x00000002, 0x00040020, 0x00000034, 0x00000001,
    0x00000006, 0x00040020, 0x0000003a, 0x00000003,
    0x0000002d, 0x0004003b, 0x0000003a, 0x0000003c,
    0x00000003, 0x00040020, 0x0000003d, 0x00000001,
    0x0000002d, 0x0004003b, 0x0000003d, 0x0000003e,
    0x00000001, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x00000008, 0x00000009, 0x00000007,
    0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c,
    0x0007004f, 0x00000007, 0x0000000e, 0x0000000d,
    0x0000000d, 0x00000000, 0x00000001, 0x0003003e,
    0x00000009, 0x0000000e, 0x00050041, 0x00000014,
    0x00000015, 0x00000011, 0x00000013, 0x0004003d,
    0x00000006, 0x00000016, 0x00000015, 0x000500be,
    0x00000018, 0x00000019, 0x00000016, 0x00000017,
    0x000300f7, 0x0000001b, 0x00000000, 0x000400fa,
    0x00000019, 0x0000001a, 0x00000025, 0x000200f8,
    0x0000001a, 0x00050041, 0x00000014, 0x0000001c,
    0x00000011, 0x00000013, 0x0004003d, 0x00000006,
    0x0000001d, 0x0000001c, 0x00050041, 0x00000020,
    0x00000021, 0x00000009, 0x0000001f, 0x0004003d,
    0x00000006, 0x00000022, 0x00000021, 0x00050088,
    0x00000006, 0x00000023, 0x00000022, 0x0000001d,
    0x00050041, 0x00000020, 0x00000024, 0x00000009,
    0x0000001f, 0x0003003e, 0x00000024, 0x00000023,
    0x000200f9, 0x0000001b, 0x000200f8, 0x00000025,
    0x00050041, 0x00000014, 0x00000026, 0x00000011,
    0x00000013, 0x0004003d, 0x00000006, 0x00000027,
    0x00000026, 0x00050041, 0x00000020, 0x00000029,
    0x00000009, 0x00000028, 0x0004003d, 0x00000006,
    0x0000002a, 0x00000029, 0x00050085, 0x00000006,
    0x0000002b, 0x0000002a, 0x00000027, 0x00050041,
    0x00000020, 0x0000002c, 0x00000009, 0x00000028,
    0x0003003e, 0x0000002c, 0x0000002b, 0x000200f9,
    0x0000001b, 0x000200f8, 0x0000001b, 0x0004003d,
    0x00000007, 0x00000032, 0x00000009, 0x00050041,
    0x00000034, 0x00000035, 0x0000000c, 0x00000033,
    0x0004003d, 0x00000006, 0x00000036, 0x00000035,
    0x00050051, 0x00000006, 0x00000037, 0x00000032,
    0x00000000, 0x00050051, 0x00000006, 0x00000038,
    0x00000032, 0x00000001, 0x00070050, 0x0000002d,
    0x00000039, 0x00000037, 0x00000038, 0x00000036,
    0x00000017, 0x00050041, 0x0000003a, 0x0000003b,
    0x00000031, 0x00000013, 0x0003003e, 0x0000003b,
    0x00000039, 0x0004003d, 0x0000002d, 0x0000003f,
    0x0000003e, 0x0003003e, 0x0000003c, 0x0000003f,
    0x000100fd, 0x00010038
};

// Fragment shader simples (arestas da letra F e bordas do triangulo):
//   #version 450
//   layout(location = 0) in vec4 fragColor;
//   layout(location = 0) out vec4 outColor;
//   void main() { outColor = fragColor; }
static const uint32_t kFragShaderSpirv[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x0000000d,
    0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d,
    0x00000000, 0x00000009, 0x0000000b, 0x00030010,
    0x00000004, 0x00000007, 0x00030003, 0x00000002,
    0x000001c2, 0x000a0004, 0x475f4c47, 0x4c474f4f,
    0x70635f45, 0x74735f70, 0x5f656c79, 0x656e696c,
    0x7269645f, 0x69746365, 0x00006576, 0x00080004,
    0x475f4c47, 0x4c474f4f, 0x6e695f45, 0x64756c63,
    0x69645f65, 0x74636572, 0x00657669, 0x00040005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00050005,
    0x00000009, 0x4374756f, 0x726f6c6f, 0x00000000,
    0x00050005, 0x0000000b, 0x67617266, 0x6f6c6f43,
    0x00000072, 0x00040047, 0x00000009, 0x0000001e,
    0x00000000, 0x00040047, 0x0000000b, 0x0000001e,
    0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006,
    0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040020, 0x00000008, 0x00000003,
    0x00000007, 0x0004003b, 0x00000008, 0x00000009,
    0x00000003, 0x00040020, 0x0000000a, 0x00000001,
    0x00000007, 0x0004003b, 0x0000000a, 0x0000000b,
    0x00000001, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003d, 0x00000007, 0x0000000c, 0x0000000b,
    0x0003003e, 0x00000009, 0x0000000c, 0x000100fd,
    0x00010038
};

// Vertex shader fullscreen (triangulo procedural para copiar o fundo nitido):
//   #version 450
//   layout(location = 0) out vec2 outUv;
//   void main() {
//       vec2 pos = vec2((gl_VertexIndex == 2) ? 3.0 : -1.0,
//                       (gl_VertexIndex == 1) ? 3.0 : -1.0);
//       outUv = pos * 0.5 + 0.5;
//       gl_Position = vec4(pos, 0.99, 1.0);
//   }
static const uint32_t kFullscreenVertShaderSpirv[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x00000030,
    0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d,
    0x00000000, 0x0000000c, 0x0000001a, 0x00000026,
    0x00030003, 0x00000002, 0x000001c2, 0x000a0004,
    0x475f4c47, 0x4c474f4f, 0x70635f45, 0x74735f70,
    0x5f656c79, 0x656e696c, 0x7269645f, 0x69746365,
    0x00006576, 0x00080004, 0x475f4c47, 0x4c474f4f,
    0x6e695f45, 0x64756c63, 0x69645f65, 0x74636572,
    0x00657669, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00030005, 0x00000009, 0x00736f70,
    0x00060005, 0x0000000c, 0x565f6c67, 0x65747265,
    0x646e4978, 0x00007865, 0x00040005, 0x0000001a,
    0x5574756f, 0x00000076, 0x00060005, 0x00000024,
    0x505f6c67, 0x65567265, 0x78657472, 0x00000000,
    0x00060006, 0x00000024, 0x00000000, 0x505f6c67,
    0x7469736f, 0x006e6f69, 0x00070006, 0x00000024,
    0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953,
    0x00000000, 0x00070006, 0x00000024, 0x00000002,
    0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e,
    0x00070006, 0x00000024, 0x00000003, 0x435f6c67,
    0x446c6c75, 0x61747369, 0x0065636e, 0x00030005,
    0x00000026, 0x00000000, 0x00040047, 0x0000000c,
    0x0000000b, 0x0000002a, 0x00040047, 0x0000001a,
    0x0000001e, 0x00000000, 0x00030047, 0x00000024,
    0x00000002, 0x00050048, 0x00000024, 0x00000000,
    0x0000000b, 0x00000000, 0x00050048, 0x00000024,
    0x00000001, 0x0000000b, 0x00000001, 0x00050048,
    0x00000024, 0x00000002, 0x0000000b, 0x00000003,
    0x00050048, 0x00000024, 0x00000003, 0x0000000b,
    0x00000004, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006,
    0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000002, 0x00040020, 0x00000008, 0x00000007,
    0x00000007, 0x00040015, 0x0000000a, 0x00000020,
    0x00000001, 0x00040020, 0x0000000b, 0x00000001,
    0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
    0x00000001, 0x0004002b, 0x0000000a, 0x0000000e,
    0x00000002, 0x00020014, 0x0000000f, 0x0004002b,
    0x00000006, 0x00000011, 0x40400000, 0x0004002b,
    0x00000006, 0x00000012, 0xbf800000, 0x0004002b,
    0x0000000a, 0x00000015, 0x00000001, 0x00040020,
    0x00000019, 0x00000003, 0x00000007, 0x0004003b,
    0x00000019, 0x0000001a, 0x00000003, 0x0004002b,
    0x00000006, 0x0000001c, 0x3f000000, 0x00040017,
    0x00000020, 0x00000006, 0x00000004, 0x00040015,
    0x00000021, 0x00000020, 0x00000000, 0x0004002b,
    0x00000021, 0x00000022, 0x00000001, 0x0004001c,
    0x00000023, 0x00000006, 0x00000022, 0x0006001e,
    0x00000024, 0x00000020, 0x00000006, 0x00000023,
    0x00000023, 0x00040020, 0x00000025, 0x00000003,
    0x00000024, 0x0004003b, 0x00000025, 0x00000026,
    0x00000003, 0x0004002b, 0x0000000a, 0x00000027,
    0x00000000, 0x0004002b, 0x00000006, 0x00000029,
    0x3f7d70a4, 0x0004002b, 0x00000006, 0x0000002a,
    0x3f800000, 0x00040020, 0x0000002e, 0x00000003,
    0x00000020, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x00000008, 0x00000009, 0x00000007,
    0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c,
    0x000500aa, 0x0000000f, 0x00000010, 0x0000000d,
    0x0000000e, 0x000600a9, 0x00000006, 0x00000013,
    0x00000010, 0x00000011, 0x00000012, 0x0004003d,
    0x0000000a, 0x00000014, 0x0000000c, 0x000500aa,
    0x0000000f, 0x00000016, 0x00000014, 0x00000015,
    0x000600a9, 0x00000006, 0x00000017, 0x00000016,
    0x00000011, 0x00000012, 0x00050050, 0x00000007,
    0x00000018, 0x00000013, 0x00000017, 0x0003003e,
    0x00000009, 0x00000018, 0x0004003d, 0x00000007,
    0x0000001b, 0x00000009, 0x0005008e, 0x00000007,
    0x0000001d, 0x0000001b, 0x0000001c, 0x00050050,
    0x00000007, 0x0000001e, 0x0000001c, 0x0000001c,
    0x00050081, 0x00000007, 0x0000001f, 0x0000001d,
    0x0000001e, 0x0003003e, 0x0000001a, 0x0000001f,
    0x0004003d, 0x00000007, 0x00000028, 0x00000009,
    0x00050051, 0x00000006, 0x0000002b, 0x00000028,
    0x00000000, 0x00050051, 0x00000006, 0x0000002c,
    0x00000028, 0x00000001, 0x00070050, 0x00000020,
    0x0000002d, 0x0000002b, 0x0000002c, 0x00000029,
    0x0000002a, 0x00050041, 0x0000002e, 0x0000002f,
    0x00000026, 0x00000027, 0x0003003e, 0x0000002f,
    0x0000002d, 0x000100fd, 0x00010038
};

// Fragment shader de copia nitida do fundo:
//   #version 450
//   layout(set = 0, binding = 0) uniform sampler2D bgTex;
//   layout(location = 0) in vec2 inUv;
//   layout(location = 0) out vec4 outColor;
//   void main() { outColor = texture(bgTex, inUv); }
static const uint32_t kCopyFragShaderSpirv[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x00000014,
    0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d,
    0x00000000, 0x00000009, 0x00000011, 0x00030010,
    0x00000004, 0x00000007, 0x00030003, 0x00000002,
    0x000001c2, 0x000a0004, 0x475f4c47, 0x4c474f4f,
    0x70635f45, 0x74735f70, 0x5f656c79, 0x656e696c,
    0x7269645f, 0x69746365, 0x00006576, 0x00080004,
    0x475f4c47, 0x4c474f4f, 0x6e695f45, 0x64756c63,
    0x69645f65, 0x74636572, 0x00657669, 0x00040005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00050005,
    0x00000009, 0x4374756f, 0x726f6c6f, 0x00000000,
    0x00040005, 0x0000000d, 0x65546762, 0x00000078,
    0x00040005, 0x00000011, 0x76556e69, 0x00000000,
    0x00040047, 0x00000009, 0x0000001e, 0x00000000,
    0x00040047, 0x0000000d, 0x00000021, 0x00000000,
    0x00040047, 0x0000000d, 0x00000022, 0x00000000,
    0x00040047, 0x00000011, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040020, 0x00000008, 0x00000003, 0x00000007,
    0x0004003b, 0x00000008, 0x00000009, 0x00000003,
    0x00090019, 0x0000000a, 0x00000006, 0x00000001,
    0x00000000, 0x00000000, 0x00000000, 0x00000001,
    0x00000000, 0x0003001b, 0x0000000b, 0x0000000a,
    0x00040020, 0x0000000c, 0x00000000, 0x0000000b,
    0x0004003b, 0x0000000c, 0x0000000d, 0x00000000,
    0x00040017, 0x0000000f, 0x00000006, 0x00000002,
    0x00040020, 0x00000010, 0x00000001, 0x0000000f,
    0x0004003b, 0x00000010, 0x00000011, 0x00000001,
    0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003d,
    0x0000000b, 0x0000000e, 0x0000000d, 0x0004003d,
    0x0000000f, 0x00000012, 0x00000011, 0x00050057,
    0x00000007, 0x00000013, 0x0000000e, 0x00000012,
    0x0003003e, 0x00000009, 0x00000013, 0x000100fd,
    0x00010038
};

// Fragment shader de vidro fosco (Gaussian blur 11x11 sobre bgTex + mistura com cor translucida do triangulo):
//   #version 450
//   layout(set = 0, binding = 0) uniform sampler2D bgTex;
//   layout(push_constant) uniform PushConstants { float aspect; float width; float height; } pc;
//   layout(location = 0) in vec4 fragColor;
//   layout(location = 0) out vec4 outColor;
//   void main() {
//       vec2 invSize = 1.0 / vec2(pc.width, pc.height);
//       vec2 uv = gl_FragCoord.xy * invSize;
//       // Kernel Gaussiano 11x11 (kRadius = 5, kStep = 1.6 px, sigma = 3.8 px)
//       vec3 blurredBg = ...;
//       outColor = vec4(mix(blurredBg, fragColor.rgb, fragColor.a), 1.0);
//   }
static const uint32_t kFrostedFragShaderSpirv[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x0000007b,
    0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d,
    0x00000000, 0x0000001c, 0x0000006a, 0x00000075,
    0x00030010, 0x00000004, 0x00000007, 0x00030003,
    0x00000002, 0x000001c2, 0x000a0004, 0x475f4c47,
    0x4c474f4f, 0x70635f45, 0x74735f70, 0x5f656c79,
    0x656e696c, 0x7269645f, 0x69746365, 0x00006576,
    0x00080004, 0x475f4c47, 0x4c474f4f, 0x6e695f45,
    0x64756c63, 0x69645f65, 0x74636572, 0x00657669,
    0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000009, 0x53766e69, 0x00657a69,
    0x00060005, 0x0000000b, 0x68737550, 0x736e6f43,
    0x746e6174, 0x00000073, 0x00050006, 0x0000000b,
    0x00000000, 0x65707361, 0x00007463, 0x00050006,
    0x0000000b, 0x00000001, 0x74646977, 0x00000068,
    0x00050006, 0x0000000b, 0x00000002, 0x67696568,
    0x00007468, 0x00030005, 0x0000000d, 0x00006370,
    0x00030005, 0x00000019, 0x00007675, 0x00060005,
    0x0000001c, 0x465f6c67, 0x43676172, 0x64726f6f,
    0x00000000, 0x00040005, 0x00000023, 0x75636361,
    0x0000006d, 0x00050005, 0x00000027, 0x67696577,
    0x75537468, 0x0000006d, 0x00030005, 0x00000029,
    0x00007964, 0x00030005, 0x00000034, 0x00007864,
    0x00050005, 0x0000003c, 0x7366666f, 0x78507465,
    0x00000000, 0x00030005, 0x00000044, 0x00000077,
    0x00040005, 0x0000004f, 0x65546762, 0x00000078,
    0x00050005, 0x00000063, 0x72756c62, 0x42646572,
    0x00000067, 0x00050005, 0x00000068, 0x616e6966,
    0x6267526c, 0x00000000, 0x00050005, 0x0000006a,
    0x67617266, 0x6f6c6f43, 0x00000072, 0x00050005,
    0x00000075, 0x4374756f, 0x726f6c6f, 0x00000000,
    0x00030047, 0x0000000b, 0x00000002, 0x00050048,
    0x0000000b, 0x00000000, 0x00000023, 0x00000000,
    0x00050048, 0x0000000b, 0x00000001, 0x00000023,
    0x00000004, 0x00050048, 0x0000000b, 0x00000002,
    0x00000023, 0x00000008, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000000f, 0x00040047, 0x0000004f,
    0x00000021, 0x00000000, 0x00040047, 0x0000004f,
    0x00000022, 0x00000000, 0x00040047, 0x0000006a,
    0x0000001e, 0x00000000, 0x00040047, 0x00000075,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000002, 0x00040020, 0x00000008,
    0x00000007, 0x00000007, 0x0004002b, 0x00000006,
    0x0000000a, 0x3f800000, 0x0005001e, 0x0000000b,
    0x00000006, 0x00000006, 0x00000006, 0x00040020,
    0x0000000c, 0x00000009, 0x0000000b, 0x0004003b,
    0x0000000c, 0x0000000d, 0x00000009, 0x00040015,
    0x0000000e, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000001, 0x00040020,
    0x00000010, 0x00000009, 0x00000006, 0x0004002b,
    0x0000000e, 0x00000013, 0x00000002, 0x00040017,
    0x0000001a, 0x00000006, 0x00000004, 0x00040020,
    0x0000001b, 0x00000001, 0x0000001a, 0x0004003b,
    0x0000001b, 0x0000001c, 0x00000001, 0x00040017,
    0x00000021, 0x00000006, 0x00000003, 0x00040020,
    0x00000022, 0x00000007, 0x00000021, 0x0004002b,
    0x00000006, 0x00000024, 0x00000000, 0x0006002c,
    0x00000021, 0x00000025, 0x00000024, 0x00000024,
    0x00000024, 0x00040020, 0x00000026, 0x00000007,
    0x00000006, 0x00040020, 0x00000028, 0x00000007,
    0x0000000e, 0x0004002b, 0x0000000e, 0x0000002a,
    0xfffffffb, 0x0004002b, 0x0000000e, 0x00000031,
    0x00000005, 0x00020014, 0x00000032, 0x0004002b,
    0x00000006, 0x00000042, 0x3fcccccd, 0x0004002b,
    0x00000006, 0x00000049, 0x3d0dd409, 0x00090019,
    0x0000004c, 0x00000006, 0x00000001, 0x00000000,
    0x00000000, 0x00000000, 0x00000001, 0x00000000,
    0x0003001b, 0x0000004d, 0x0000004c, 0x00040020,
    0x0000004e, 0x00000000, 0x0000004d, 0x0004003b,
    0x0000004e, 0x0000004f, 0x00000000, 0x0004003b,
    0x0000001b, 0x0000006a, 0x00000001, 0x00040015,
    0x0000006d, 0x00000020, 0x00000000, 0x0004002b,
    0x0000006d, 0x0000006e, 0x00000003, 0x00040020,
    0x0000006f, 0x00000001, 0x00000006, 0x00040020,
    0x00000074, 0x00000003, 0x0000001a, 0x0004003b,
    0x00000074, 0x00000075, 0x00000003, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0004003b, 0x00000008,
    0x00000009, 0x00000007, 0x0004003b, 0x00000008,
    0x00000019, 0x00000007, 0x0004003b, 0x00000022,
    0x00000023, 0x00000007, 0x0004003b, 0x00000026,
    0x00000027, 0x00000007, 0x0004003b, 0x00000028,
    0x00000029, 0x00000007, 0x0004003b, 0x00000028,
    0x00000034, 0x00000007, 0x0004003b, 0x00000008,
    0x0000003c, 0x00000007, 0x0004003b, 0x00000026,
    0x00000044, 0x00000007, 0x0004003b, 0x00000022,
    0x00000063, 0x00000007, 0x0004003b, 0x00000022,
    0x00000068, 0x00000007, 0x00050041, 0x00000010,
    0x00000011, 0x0000000d, 0x0000000f, 0x0004003d,
    0x00000006, 0x00000012, 0x00000011, 0x00050041,
    0x00000010, 0x00000014, 0x0000000d, 0x00000013,
    0x0004003d, 0x00000006, 0x00000015, 0x00000014,
    0x00050050, 0x00000007, 0x00000016, 0x00000012,
    0x00000015, 0x00050050, 0x00000007, 0x00000017,
    0x0000000a, 0x0000000a, 0x00050088, 0x00000007,
    0x00000018, 0x00000017, 0x00000016, 0x0003003e,
    0x00000009, 0x00000018, 0x0004003d, 0x0000001a,
    0x0000001d, 0x0000001c, 0x0007004f, 0x00000007,
    0x0000001e, 0x0000001d, 0x0000001d, 0x00000000,
    0x00000001, 0x0004003d, 0x00000007, 0x0000001f,
    0x00000009, 0x00050085, 0x00000007, 0x00000020,
    0x0000001e, 0x0000001f, 0x0003003e, 0x00000019,
    0x00000020, 0x0003003e, 0x00000023, 0x00000025,
    0x0003003e, 0x00000027, 0x00000024, 0x0003003e,
    0x00000029, 0x0000002a, 0x000200f9, 0x0000002b,
    0x000200f8, 0x0000002b, 0x000400f6, 0x0000002d,
    0x0000002e, 0x00000000, 0x000200f9, 0x0000002f,
    0x000200f8, 0x0000002f, 0x0004003d, 0x0000000e,
    0x00000030, 0x00000029, 0x000500b3, 0x00000032,
    0x00000033, 0x00000030, 0x00000031, 0x000400fa,
    0x00000033, 0x0000002c, 0x0000002d, 0x000200f8,
    0x0000002c, 0x0003003e, 0x00000034, 0x0000002a,
    0x000200f9, 0x00000035, 0x000200f8, 0x00000035,
    0x000400f6, 0x00000037, 0x00000038, 0x00000000,
    0x000200f9, 0x00000039, 0x000200f8, 0x00000039,
    0x0004003d, 0x0000000e, 0x0000003a, 0x00000034,
    0x000500b3, 0x00000032, 0x0000003b, 0x0000003a,
    0x00000031, 0x000400fa, 0x0000003b, 0x00000036,
    0x00000037, 0x000200f8, 0x00000036, 0x0004003d,
    0x0000000e, 0x0000003d, 0x00000034, 0x0004006f,
    0x00000006, 0x0000003e, 0x0000003d, 0x0004003d,
    0x0000000e, 0x0000003f, 0x00000029, 0x0004006f,
    0x00000006, 0x00000040, 0x0000003f, 0x00050050,
    0x00000007, 0x00000041, 0x0000003e, 0x00000040,
    0x0005008e, 0x00000007, 0x00000043, 0x00000041,
    0x00000042, 0x0003003e, 0x0000003c, 0x00000043,
    0x0004003d, 0x00000007, 0x00000045, 0x0000003c,
    0x0004003d, 0x00000007, 0x00000046, 0x0000003c,
    0x00050094, 0x00000006, 0x00000047, 0x00000045,
    0x00000046, 0x0004007f, 0x00000006, 0x00000048,
    0x00000047, 0x00050085, 0x00000006, 0x0000004a,
    0x00000048, 0x00000049, 0x0006000c, 0x00000006,
    0x0000004b, 0x00000001, 0x0000001b, 0x0000004a,
    0x0003003e, 0x00000044, 0x0000004b, 0x0004003d,
    0x0000004d, 0x00000050, 0x0000004f, 0x0004003d,
    0x00000007, 0x00000051, 0x00000019, 0x0004003d,
    0x00000007, 0x00000052, 0x0000003c, 0x0004003d,
    0x00000007, 0x00000053, 0x00000009, 0x00050085,
    0x00000007, 0x00000054, 0x00000052, 0x00000053,
    0x00050081, 0x00000007, 0x00000055, 0x00000051,
    0x00000054, 0x00050057, 0x0000001a, 0x00000056,
    0x00000050, 0x00000055, 0x0008004f, 0x00000021,
    0x00000057, 0x00000056, 0x00000056, 0x00000000,
    0x00000001, 0x00000002, 0x0004003d, 0x00000006,
    0x00000058, 0x00000044, 0x0005008e, 0x00000021,
    0x00000059, 0x00000057, 0x00000058, 0x0004003d,
    0x00000021, 0x0000005a, 0x00000023, 0x00050081,
    0x00000021, 0x0000005b, 0x0000005a, 0x00000059,
    0x0003003e, 0x00000023, 0x0000005b, 0x0004003d,
    0x00000006, 0x0000005c, 0x00000044, 0x0004003d,
    0x00000006, 0x0000005d, 0x00000027, 0x00050081,
    0x00000006, 0x0000005e, 0x0000005d, 0x0000005c,
    0x0003003e, 0x00000027, 0x0000005e, 0x000200f9,
    0x00000038, 0x000200f8, 0x00000038, 0x0004003d,
    0x0000000e, 0x0000005f, 0x00000034, 0x00050080,
    0x0000000e, 0x00000060, 0x0000005f, 0x0000000f,
    0x0003003e, 0x00000034, 0x00000060, 0x000200f9,
    0x00000035, 0x000200f8, 0x00000037, 0x000200f9,
    0x0000002e, 0x000200f8, 0x0000002e, 0x0004003d,
    0x0000000e, 0x00000061, 0x00000029, 0x00050080,
    0x0000000e, 0x00000062, 0x00000061, 0x0000000f,
    0x0003003e, 0x00000029, 0x00000062, 0x000200f9,
    0x0000002b, 0x000200f8, 0x0000002d, 0x0004003d,
    0x00000021, 0x00000064, 0x00000023, 0x0004003d,
    0x00000006, 0x00000065, 0x00000027, 0x00060050,
    0x00000021, 0x00000066, 0x00000065, 0x00000065,
    0x00000065, 0x00050088, 0x00000021, 0x00000067,
    0x00000064, 0x00000066, 0x0003003e, 0x00000063,
    0x00000067, 0x0004003d, 0x00000021, 0x00000069,
    0x00000063, 0x0004003d, 0x0000001a, 0x0000006b,
    0x0000006a, 0x0008004f, 0x00000021, 0x0000006c,
    0x0000006b, 0x0000006b, 0x00000000, 0x00000001,
    0x00000002, 0x00050041, 0x0000006f, 0x00000070,
    0x0000006a, 0x0000006e, 0x0004003d, 0x00000006,
    0x00000071, 0x00000070, 0x00060050, 0x00000021,
    0x00000072, 0x00000071, 0x00000071, 0x00000071,
    0x0008000c, 0x00000021, 0x00000073, 0x00000001,
    0x0000002e, 0x00000069, 0x0000006c, 0x00000072,
    0x0003003e, 0x00000068, 0x00000073, 0x0004003d,
    0x00000021, 0x00000076, 0x00000068, 0x00050051,
    0x00000006, 0x00000077, 0x00000076, 0x00000000,
    0x00050051, 0x00000006, 0x00000078, 0x00000076,
    0x00000001, 0x00050051, 0x00000006, 0x00000079,
    0x00000076, 0x00000002, 0x00070050, 0x0000001a,
    0x0000007a, 0x00000077, 0x00000078, 0x00000079,
    0x0000000a, 0x0003003e, 0x00000075, 0x0000007a,
    0x000100fd, 0x00010038
};

struct PushConstants {
    float aspect;
    float width;
    float height;
};

// ============================================================================
// Geometria da cena: Letra "F" (opaca, atras) + Triangulo (transparente, frente)
// ============================================================================

struct Vertex {
    float pos[3];   // Coordenadas em Vulkan NDC (Y cresce para baixo; Z=0 frente, Z=1 fundo)
    float color[4]; // Cor RGBA linear (A = opacidade)

    static vk::VertexInputBindingDescription getBindingDescription() {
        return vk::VertexInputBindingDescription(0, sizeof(Vertex), vk::VertexInputRate::eVertex);
    }

    static std::array<vk::VertexInputAttributeDescription, 2> getAttributeDescriptions() {
        return {
            vk::VertexInputAttributeDescription(0, 0, vk::Format::eR32G32B32Sfloat, offsetof(Vertex, pos)),
            vk::VertexInputAttributeDescription(1, 0, vk::Format::eR32G32B32A32Sfloat, offsetof(Vertex, color))
        };
    }
};

struct SceneGeometry {
    std::vector<Vertex> vertices;
    uint32_t letterFVertexCount = 0;
    uint32_t triangleFillOffset = 0;
    uint32_t triangleFillVertexCount = 0;
    uint32_t triangleEdgeOffset = 0;
    uint32_t triangleEdgeVertexCount = 0;
};

std::array<float, 4> letterFColorAtY(float y) {
    // Gradiente vertical dourado-ambar vibrante (opaco: alpha = 1.0)
    // Contrasta bem tanto com o fundo escuro quanto por tras do triangulo RGB transparente.
    float t = std::clamp((y - (-0.66f)) / 1.32f, 0.0f, 1.0f);
    float r = 1.00f * (1.0f - t) + 0.96f * t;
    float g = 0.74f * (1.0f - t) + 0.30f * t;
    float b = 0.08f * (1.0f - t) + 0.03f * t;
    return {r, g, b, 1.0f};
}

Vertex makeLetterFVertex(float x, float y, float z) {
    auto c = letterFColorAtY(y);
    return Vertex{{x, y, z}, {c[0], c[1], c[2], c[3]}};
}

SceneGeometry buildSceneGeometry() {
    SceneGeometry scene;

    // 1) Letra "F" — contorno fechado de 10 vertices e 10 arestas (LINE_STRIP),
    //    sem preenchimento e sem diagonais internas, a esquerda e ATRAS do triangulo (z = 0.70).
    constexpr float kLetterZ = 0.70f;
    const std::array<std::pair<float, float>, 11> letterFContour = {{
        {-0.82f, -0.66f}, // V0: canto superior esquerdo
        { 0.16f, -0.66f}, // V1: canto superior direito da barra de cima
        { 0.16f, -0.42f}, // V2: canto inferior direito da barra de cima
        {-0.58f, -0.42f}, // V3: quina interna superior
        {-0.58f, -0.11f}, // V4: quina interna acima da barra do meio
        { 0.02f, -0.11f}, // V5: canto superior direito da barra do meio
        { 0.02f,  0.13f}, // V6: canto inferior direito da barra do meio
        {-0.58f,  0.13f}, // V7: quina interna abaixo da barra do meio
        {-0.58f,  0.66f}, // V8: canto inferior direito da haste
        {-0.82f,  0.66f}, // V9: canto inferior esquerdo da haste
        {-0.82f, -0.66f}  // Fecha o contorno de volta em V0
    }};
    for (const auto& pt : letterFContour) {
        scene.vertices.push_back(makeLetterFVertex(pt.first, pt.second, kLetterZ));
    }
    scene.letterFVertexCount = static_cast<uint32_t>(scene.vertices.size());

    // 2) Triangulo — ao lado direito e NA FRENTE da letra "F" (z = 0.30):
    //    2a) Volume interno em vidro fosco (desfoque Gaussiano sobre o fundo + 22% de cor RGB)
    //    2b) Contorno wireframe de 3 vertices e 3 arestas (LINE_STRIP)
    constexpr float kTriangleZ = 0.30f;
    constexpr float kTriangleFillAlpha = 0.22f;
    constexpr float kTriangleEdgeAlpha = 0.75f;

    scene.triangleFillOffset = static_cast<uint32_t>(scene.vertices.size());
    scene.vertices.push_back(Vertex{{ 0.12f, -0.76f, kTriangleZ}, {1.00f, 0.06f, 0.14f, kTriangleFillAlpha}}); // Topo (Vermelho)
    scene.vertices.push_back(Vertex{{ 0.92f,  0.66f, kTriangleZ}, {0.04f, 0.90f, 0.24f, kTriangleFillAlpha}}); // Base direita (Verde)
    scene.vertices.push_back(Vertex{{-0.68f,  0.66f, kTriangleZ}, {0.06f, 0.28f, 1.00f, kTriangleFillAlpha}}); // Base esquerda (Azul)
    scene.triangleFillVertexCount = 3;

    scene.triangleEdgeOffset = static_cast<uint32_t>(scene.vertices.size());
    const Vertex e0{{ 0.12f, -0.76f, kTriangleZ}, {1.00f, 0.06f, 0.14f, kTriangleEdgeAlpha}}; // Topo (Vermelho)
    const Vertex e1{{ 0.92f,  0.66f, kTriangleZ}, {0.04f, 0.90f, 0.24f, kTriangleEdgeAlpha}}; // Base direita (Verde)
    const Vertex e2{{-0.68f,  0.66f, kTriangleZ}, {0.06f, 0.28f, 1.00f, kTriangleEdgeAlpha}}; // Base esquerda (Azul)
    scene.vertices.push_back(e0);
    scene.vertices.push_back(e1);
    scene.vertices.push_back(e2);
    scene.vertices.push_back(e0); // Fecha o contorno do triangulo
    scene.triangleEdgeVertexCount = 4;

    return scene;
}

// ============================================================================
// Utilitarios Vulkan
// ============================================================================

struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;

    bool isComplete(bool requirePresent) const {
        return graphicsFamily.has_value() && (!requirePresent || presentFamily.has_value());
    }
};

struct SwapChainSupportDetails {
    vk::SurfaceCapabilitiesKHR capabilities{};
    std::vector<vk::SurfaceFormatKHR> formats;
    std::vector<vk::PresentModeKHR> presentModes;
};

struct ImageResource {
    vk::Image image;
    vk::DeviceMemory memory;
    vk::ImageView view;

    void destroy(vk::Device device) {
        if (view)   device.destroyImageView(view);
        if (image)  device.destroyImage(image);
        if (memory) device.freeMemory(memory);
        view = nullptr;
        image = nullptr;
        memory = nullptr;
    }
};

uint32_t findMemoryType(vk::PhysicalDevice physicalDevice, uint32_t typeFilter, vk::MemoryPropertyFlags properties) {
    vk::PhysicalDeviceMemoryProperties memProps = physicalDevice.getMemoryProperties();
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & properties) == properties) {
            return i;
        }
    }
    throw std::runtime_error("Falha ao encontrar tipo de memoria Vulkan compativel.");
}

bool hasExtension(const std::vector<vk::ExtensionProperties>& available, const char* name) {
    for (const auto& ext : available) {
        if (std::strcmp(ext.extensionName.data(), name) == 0) {
            return true;
        }
    }
    return false;
}

bool hasLayer(const std::vector<vk::LayerProperties>& available, const char* name) {
    for (const auto& layer : available) {
        if (std::strcmp(layer.layerName.data(), name) == 0) {
            return true;
        }
    }
    return false;
}

vk::Format findDepthFormat(vk::PhysicalDevice physicalDevice) {
    const std::array<vk::Format, 3> candidates = {
        vk::Format::eD32Sfloat,
        vk::Format::eD32SfloatS8Uint,
        vk::Format::eD24UnormS8Uint
    };
    for (vk::Format fmt : candidates) {
        vk::FormatProperties props = physicalDevice.getFormatProperties(fmt);
        if (props.optimalTilingFeatures & vk::FormatFeatureFlagBits::eDepthStencilAttachment) {
            return fmt;
        }
    }
    throw std::runtime_error("Nenhum formato de depth buffer suportado encontrado.");
}

ImageResource createImageResource(vk::PhysicalDevice physicalDevice,
                                  vk::Device device,
                                  uint32_t width,
                                  uint32_t height,
                                  vk::Format format,
                                  vk::ImageUsageFlags usage,
                                  vk::ImageAspectFlags aspectMask) {
    ImageResource res{};
    vk::ImageCreateInfo imgInfo(
        {},
        vk::ImageType::e2D,
        format,
        vk::Extent3D(width, height, 1),
        1, 1,
        vk::SampleCountFlagBits::e1,
        vk::ImageTiling::eOptimal,
        usage,
        vk::SharingMode::eExclusive
    );
    res.image = device.createImage(imgInfo);

    vk::MemoryRequirements memReqs = device.getImageMemoryRequirements(res.image);
    uint32_t memType = findMemoryType(physicalDevice, memReqs.memoryTypeBits, vk::MemoryPropertyFlagBits::eDeviceLocal);
    res.memory = device.allocateMemory(vk::MemoryAllocateInfo(memReqs.size, memType));
    device.bindImageMemory(res.image, res.memory, 0);

    vk::ImageViewCreateInfo viewInfo(
        {},
        res.image,
        vk::ImageViewType::e2D,
        format,
        vk::ComponentMapping(),
        vk::ImageSubresourceRange(aspectMask, 0, 1, 0, 1)
    );
    res.view = device.createImageView(viewInfo);
    return res;
}

// ============================================================================
// Aplicacao Vulkan: HelloTriangleApp
// ============================================================================

class HelloTriangleApp {
public:
    HelloTriangleApp(bool enableValidation, std::string screenshotPath)
        : enableValidation_(enableValidation),
          screenshotPath_(std::move(screenshotPath)),
          headless_(!screenshotPath_.empty()) {}

    void run() {
        try {
            if (!headless_) {
                initWindow();
            }
            initVulkan();
            if (headless_) {
                renderOffscreenAndSavePpm();
            } else {
                mainLoop();
            }
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
    }

private:
    bool enableValidation_ = false;
    std::string screenshotPath_;
    bool headless_ = false;

    bool sdlInitialized_ = false;
    SDL_Window* window_ = nullptr;
    bool framebufferResized_ = false;

    vk::Instance instance_;
    vk::SurfaceKHR surface_;
    vk::PhysicalDevice physicalDevice_;
    QueueFamilyIndices queueIndices_;
    vk::Device device_;
    vk::Queue graphicsQueue_;
    vk::Queue presentQueue_;

    vk::Format colorFormat_ = vk::Format::eB8G8R8A8Srgb;
    vk::Format bgFormat_ = vk::Format::eR8G8B8A8Srgb;
    vk::Format depthFormat_ = vk::Format::eD32Sfloat;
    vk::Extent2D extent_{kInitialWidth, kInitialHeight};

    // Recursos do Passe 1 (fundo + letra "F" nitida para amostragem do desfoque no Passe 2)
    vk::RenderPass bgRenderPass_;
    std::vector<ImageResource> bgColors_;
    std::vector<vk::Framebuffer> bgFramebuffers_;
    vk::Sampler bgSampler_;
    vk::DescriptorSetLayout descriptorSetLayout_;
    vk::DescriptorPool descriptorPool_;
    std::vector<vk::DescriptorSet> bgDescriptorSets_;

    // Recursos da swapchain (modo janela)
    vk::SwapchainKHR swapchain_;
    std::vector<vk::Image> swapchainImages_;
    std::vector<vk::ImageView> swapchainImageViews_;
    std::vector<vk::Framebuffer> swapchainFramebuffers_;

    // Recursos offscreen (modo --screenshot)
    ImageResource offscreenColor_;
    vk::Framebuffer offscreenFramebuffer_;

    // Depth buffer compartilhado entre os quadros
    ImageResource depthResource_;

    // Pipelines e shaders
    vk::RenderPass renderPass_;
    vk::PipelineLayout pipelineLayout_;
    vk::Pipeline wireframePipeline_;       // Passe 1: letra "F" nitida em wireframe (LINE_STRIP)
    vk::Pipeline bgCopyPipeline_;          // Passe 2a: copia fundo + letra "F" nitida para a tela
    vk::Pipeline frostedTrianglePipeline_; // Passe 2b: triangulo com desfoque Gaussiano 11x11 + baixa opacidade
    vk::Pipeline transparentLinePipeline_; // Passe 2c: arestas wireframe RGB do triangulo
    float wireframeLineWidth_ = 1.0f;

    // Geometria em GPU
    SceneGeometry scene_;
    vk::Buffer vertexBuffer_;
    vk::DeviceMemory vertexBufferMemory_;

    // Comandos e sincronizacao
    vk::CommandPool commandPool_;
    std::vector<vk::CommandBuffer> commandBuffers_;
    std::vector<vk::Semaphore> imageAvailableSemaphores_;
    std::vector<vk::Semaphore> renderFinishedSemaphores_;
    std::vector<vk::Fence> inFlightFences_;
    size_t currentFrame_ = 0;

    void initWindow() {
        if (!SDL_Init(SDL_INIT_VIDEO)) {
            throw std::runtime_error(std::string("Falha ao inicializar SDL3: ") + SDL_GetError());
        }
        sdlInitialized_ = true;
        window_ = SDL_CreateWindow(
            "Vulkan Hello Triangle + Letra F (Triangulo Transparente)",
            static_cast<int>(kInitialWidth),
            static_cast<int>(kInitialHeight),
            SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE
        );
        if (!window_) {
            throw std::runtime_error(std::string("Falha ao criar janela SDL3: ") + SDL_GetError());
        }
    }

    void initVulkan() {
        createInstance();
        if (!headless_) {
            createSurface();
        }
        pickPhysicalDevice();
        createLogicalDevice();
        depthFormat_ = findDepthFormat(physicalDevice_);

        if (headless_) {
            colorFormat_ = vk::Format::eR8G8B8A8Srgb;
            extent_ = vk::Extent2D(kInitialWidth, kInitialHeight);
            createBgRenderPass();
            createRenderPass(vk::ImageLayout::eTransferSrcOptimal);
            createDescriptorResources();
            createGraphicsPipelines();
            createBgTargets();
            createOffscreenTargets();
        } else {
            createSwapchain();
            createSwapchainImageViews();
            createBgRenderPass();
            createRenderPass(vk::ImageLayout::ePresentSrcKHR);
            createDescriptorResources();
            createGraphicsPipelines();
            createBgTargets();
            createDepthResources();
            createSwapchainFramebuffers();
        }

        createCommandPool();
        createVertexBuffer();
        createCommandBuffers();
        if (!headless_) {
            createSyncObjects();
        }
    }

    void createInstance() {
        vk::ApplicationInfo appInfo("HelloTriangleF", 1, "CG-IPRJ", 1, VK_API_VERSION_1_0);

        auto availableExts = vk::enumerateInstanceExtensionProperties();
        std::vector<const char*> extensions;

        if (!headless_) {
            Uint32 sdlExtCount = 0;
            char const* const* sdlExts = SDL_Vulkan_GetInstanceExtensions(&sdlExtCount);
            if (!sdlExts || sdlExtCount == 0) {
                throw std::runtime_error(std::string("Falha ao obter extensoes Vulkan da SDL3: ") + SDL_GetError());
            }
            extensions.assign(sdlExts, sdlExts + sdlExtCount);
        }

        vk::InstanceCreateFlags flags{};
        if (hasExtension(availableExts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            flags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
        }

        std::vector<const char*> layers;
        if (enableValidation_) {
            auto availableLayers = vk::enumerateInstanceLayerProperties();
            if (hasLayer(availableLayers, "VK_LAYER_KHRONOS_validation")) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                std::cout << "[Vulkan] Validation layer ativada: VK_LAYER_KHRONOS_validation\n";
            } else {
                std::cerr << "[Vulkan] Aviso: VK_LAYER_KHRONOS_validation nao encontrada.\n";
            }
        }

        vk::InstanceCreateInfo createInfo(
            flags,
            &appInfo,
            static_cast<uint32_t>(layers.size()), layers.data(),
            static_cast<uint32_t>(extensions.size()), extensions.data()
        );
        instance_ = vk::createInstance(createInfo);
    }

    void createSurface() {
        VkSurfaceKHR rawSurface = VK_NULL_HANDLE;
        if (!SDL_Vulkan_CreateSurface(window_, static_cast<VkInstance>(instance_), nullptr, &rawSurface)) {
            throw std::runtime_error(std::string("Falha ao criar VkSurfaceKHR via SDL3: ") + SDL_GetError());
        }
        surface_ = vk::SurfaceKHR(rawSurface);
    }

    QueueFamilyIndices findQueueFamilies(vk::PhysicalDevice dev) const {
        QueueFamilyIndices indices;
        auto families = dev.getQueueFamilyProperties();
        for (uint32_t i = 0; i < static_cast<uint32_t>(families.size()); ++i) {
            if (families[i].queueFlags & vk::QueueFlagBits::eGraphics) {
                indices.graphicsFamily = i;
            }
            if (!headless_ && dev.getSurfaceSupportKHR(i, surface_)) {
                indices.presentFamily = i;
            }
            if (indices.isComplete(!headless_)) {
                break;
            }
        }
        return indices;
    }

    SwapChainSupportDetails querySwapChainSupport(vk::PhysicalDevice dev) const {
        SwapChainSupportDetails details;
        details.capabilities = dev.getSurfaceCapabilitiesKHR(surface_);
        details.formats = dev.getSurfaceFormatsKHR(surface_);
        details.presentModes = dev.getSurfacePresentModesKHR(surface_);
        return details;
    }

    bool isDeviceSuitable(vk::PhysicalDevice dev) const {
        QueueFamilyIndices indices = findQueueFamilies(dev);
        if (!indices.isComplete(!headless_)) {
            return false;
        }
        if (!headless_) {
            auto exts = dev.enumerateDeviceExtensionProperties();
            if (!hasExtension(exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
                return false;
            }
            auto swapSupport = querySwapChainSupport(dev);
            if (swapSupport.formats.empty() || swapSupport.presentModes.empty()) {
                return false;
            }
        }
        return true;
    }

    void pickPhysicalDevice() {
        auto devices = instance_.enumeratePhysicalDevices();
        if (devices.empty()) {
            throw std::runtime_error("Nenhuma GPU com suporte a Vulkan encontrada.");
        }

        vk::PhysicalDevice bestDevice;
        int bestScore = -1;

        for (const auto& dev : devices) {
            if (!isDeviceSuitable(dev)) {
                continue;
            }
            auto props = dev.getProperties();
            int score = 1;
            if (props.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
                score = 100;
            } else if (props.deviceType == vk::PhysicalDeviceType::eIntegratedGpu) {
                score = 50;
            }
            if (score > bestScore) {
                bestScore = score;
                bestDevice = dev;
            }
        }

        if (!bestDevice) {
            throw std::runtime_error("Nenhuma GPU adequada para renderizacao grafica encontrada.");
        }

        physicalDevice_ = bestDevice;
        queueIndices_ = findQueueFamilies(physicalDevice_);
        std::cout << "[Vulkan] GPU selecionada: " << physicalDevice_.getProperties().deviceName << "\n";
    }

    void createLogicalDevice() {
        std::set<uint32_t> uniqueFamilies = {queueIndices_.graphicsFamily.value()};
        if (!headless_) {
            uniqueFamilies.insert(queueIndices_.presentFamily.value());
        }

        float queuePriority = 1.0f;
        std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
        for (uint32_t family : uniqueFamilies) {
            queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags{}, family, 1, &queuePriority);
        }

        std::vector<const char*> deviceExtensions;
        if (!headless_) {
            deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        }
        auto availableExts = physicalDevice_.enumerateDeviceExtensionProperties();
        if (hasExtension(availableExts, "VK_KHR_portability_subset")) {
            deviceExtensions.push_back("VK_KHR_portability_subset");
        }

        vk::PhysicalDeviceFeatures supportedFeatures = physicalDevice_.getFeatures();
        vk::PhysicalDeviceFeatures features{};
        if (supportedFeatures.wideLines) {
            auto limits = physicalDevice_.getProperties().limits;
            features.wideLines = VK_TRUE;
            wireframeLineWidth_ = std::clamp(2.5f, limits.lineWidthRange[0], limits.lineWidthRange[1]);
        } else {
            wireframeLineWidth_ = 1.0f;
        }

        vk::DeviceCreateInfo createInfo(
            {},
            static_cast<uint32_t>(queueCreateInfos.size()), queueCreateInfos.data(),
            0, nullptr,
            static_cast<uint32_t>(deviceExtensions.size()), deviceExtensions.data(),
            &features
        );

        device_ = physicalDevice_.createDevice(createInfo);
        graphicsQueue_ = device_.getQueue(queueIndices_.graphicsFamily.value(), 0);
        if (!headless_) {
            presentQueue_ = device_.getQueue(queueIndices_.presentFamily.value(), 0);
        }
    }

    vk::SurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<vk::SurfaceFormatKHR>& formats) const {
        for (const auto& fmt : formats) {
            if (fmt.format == vk::Format::eB8G8R8A8Srgb &&
                fmt.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
                return fmt;
            }
        }
        for (const auto& fmt : formats) {
            if (fmt.format == vk::Format::eR8G8B8A8Srgb &&
                fmt.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
                return fmt;
            }
        }
        return formats[0];
    }

    vk::PresentModeKHR chooseSwapPresentMode(const std::vector<vk::PresentModeKHR>& modes) const {
        for (const auto& mode : modes) {
            if (mode == vk::PresentModeKHR::eMailbox) {
                return mode;
            }
        }
        return vk::PresentModeKHR::eFifo;
    }

    vk::Extent2D chooseSwapExtent(const vk::SurfaceCapabilitiesKHR& caps) const {
        if (caps.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
            return caps.currentExtent;
        }
        int w = 0;
        int h = 0;
        SDL_GetWindowSizeInPixels(window_, &w, &h);
        vk::Extent2D actual(static_cast<uint32_t>(std::max(w, 1)), static_cast<uint32_t>(std::max(h, 1)));
        actual.width = std::clamp(actual.width, caps.minImageExtent.width, caps.maxImageExtent.width);
        actual.height = std::clamp(actual.height, caps.minImageExtent.height, caps.maxImageExtent.height);
        return actual;
    }

    void createSwapchain() {
        SwapChainSupportDetails support = querySwapChainSupport(physicalDevice_);
        vk::SurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(support.formats);
        vk::PresentModeKHR presentMode = chooseSwapPresentMode(support.presentModes);
        extent_ = chooseSwapExtent(support.capabilities);
        colorFormat_ = surfaceFormat.format;

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount > 0 && imageCount > support.capabilities.maxImageCount) {
            imageCount = support.capabilities.maxImageCount;
        }

        uint32_t familyIndices[] = {
            queueIndices_.graphicsFamily.value(),
            queueIndices_.presentFamily.value()
        };

        vk::SwapchainCreateInfoKHR createInfo{};
        createInfo.surface = surface_;
        createInfo.minImageCount = imageCount;
        createInfo.imageFormat = surfaceFormat.format;
        createInfo.imageColorSpace = surfaceFormat.colorSpace;
        createInfo.imageExtent = extent_;
        createInfo.imageArrayLayers = 1;
        createInfo.imageUsage = vk::ImageUsageFlagBits::eColorAttachment;

        if (familyIndices[0] != familyIndices[1]) {
            createInfo.imageSharingMode = vk::SharingMode::eConcurrent;
            createInfo.queueFamilyIndexCount = 2;
            createInfo.pQueueFamilyIndices = familyIndices;
        } else {
            createInfo.imageSharingMode = vk::SharingMode::eExclusive;
        }

        createInfo.preTransform = support.capabilities.currentTransform;
        createInfo.compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque;
        createInfo.presentMode = presentMode;
        createInfo.clipped = VK_TRUE;

        swapchain_ = device_.createSwapchainKHR(createInfo);
        swapchainImages_ = device_.getSwapchainImagesKHR(swapchain_);
    }

    void createSwapchainImageViews() {
        swapchainImageViews_.resize(swapchainImages_.size());
        for (size_t i = 0; i < swapchainImages_.size(); ++i) {
            vk::ImageViewCreateInfo viewInfo(
                {},
                swapchainImages_[i],
                vk::ImageViewType::e2D,
                colorFormat_,
                vk::ComponentMapping(),
                vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)
            );
            swapchainImageViews_[i] = device_.createImageView(viewInfo);
        }
    }

    void createBgRenderPass() {
        vk::AttachmentDescription colorAttachment(
            {},
            bgFormat_,
            vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eStore,
            vk::AttachmentLoadOp::eDontCare,
            vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined,
            vk::ImageLayout::eShaderReadOnlyOptimal
        );

        vk::AttachmentReference colorRef(0, vk::ImageLayout::eColorAttachmentOptimal);
        vk::SubpassDescription subpass(
            {}, vk::PipelineBindPoint::eGraphics,
            0, nullptr,
            1, &colorRef
        );

        std::array<vk::SubpassDependency, 2> deps = {
            vk::SubpassDependency(
                VK_SUBPASS_EXTERNAL, 0,
                vk::PipelineStageFlagBits::eFragmentShader,
                vk::PipelineStageFlagBits::eColorAttachmentOutput,
                vk::AccessFlagBits::eShaderRead,
                vk::AccessFlagBits::eColorAttachmentWrite,
                vk::DependencyFlagBits::eByRegion
            ),
            vk::SubpassDependency(
                0, VK_SUBPASS_EXTERNAL,
                vk::PipelineStageFlagBits::eColorAttachmentOutput,
                vk::PipelineStageFlagBits::eFragmentShader,
                vk::AccessFlagBits::eColorAttachmentWrite,
                vk::AccessFlagBits::eShaderRead,
                vk::DependencyFlagBits::eByRegion
            )
        };

        vk::RenderPassCreateInfo rpInfo(
            {}, 1, &colorAttachment, 1, &subpass,
            static_cast<uint32_t>(deps.size()), deps.data()
        );
        bgRenderPass_ = device_.createRenderPass(rpInfo);
    }

    void createDescriptorResources() {
        vk::SamplerCreateInfo samplerInfo(
            {},
            vk::Filter::eLinear,
            vk::Filter::eLinear,
            vk::SamplerMipmapMode::eNearest,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerAddressMode::eClampToEdge,
            vk::SamplerAddressMode::eClampToEdge
        );
        bgSampler_ = device_.createSampler(samplerInfo);

        vk::DescriptorSetLayoutBinding binding(
            0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment
        );
        descriptorSetLayout_ = device_.createDescriptorSetLayout(
            vk::DescriptorSetLayoutCreateInfo({}, 1, &binding)
        );

        uint32_t count = headless_ ? 1u : static_cast<uint32_t>(kMaxFramesInFlight);
        vk::DescriptorPoolSize poolSize(vk::DescriptorType::eCombinedImageSampler, count);
        descriptorPool_ = device_.createDescriptorPool(
            vk::DescriptorPoolCreateInfo({}, count, 1, &poolSize)
        );

        std::vector<vk::DescriptorSetLayout> layouts(count, descriptorSetLayout_);
        bgDescriptorSets_ = device_.allocateDescriptorSets(
            vk::DescriptorSetAllocateInfo(descriptorPool_, count, layouts.data())
        );
    }

    void createBgTargets() {
        uint32_t count = headless_ ? 1u : static_cast<uint32_t>(kMaxFramesInFlight);
        bgColors_.resize(count);
        bgFramebuffers_.resize(count);

        for (uint32_t i = 0; i < count; ++i) {
            bgColors_[i] = createImageResource(
                physicalDevice_,
                device_,
                extent_.width,
                extent_.height,
                bgFormat_,
                vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                vk::ImageAspectFlagBits::eColor
            );

            vk::FramebufferCreateInfo fbInfo(
                {}, bgRenderPass_, 1, &bgColors_[i].view, extent_.width, extent_.height, 1
            );
            bgFramebuffers_[i] = device_.createFramebuffer(fbInfo);

            vk::DescriptorImageInfo imgInfo(
                bgSampler_, bgColors_[i].view, vk::ImageLayout::eShaderReadOnlyOptimal
            );
            vk::WriteDescriptorSet write(
                bgDescriptorSets_[i], 0, 0, 1, vk::DescriptorType::eCombinedImageSampler, &imgInfo
            );
            device_.updateDescriptorSets(1, &write, 0, nullptr);
        }
    }

    void destroyBgTargets() {
        for (auto fb : bgFramebuffers_) {
            if (fb) device_.destroyFramebuffer(fb);
        }
        bgFramebuffers_.clear();
        for (auto& img : bgColors_) {
            img.destroy(device_);
        }
        bgColors_.clear();
    }

    void createRenderPass(vk::ImageLayout colorFinalLayout) {
        vk::AttachmentDescription colorAttachment(
            {},
            colorFormat_,
            vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eStore,
            vk::AttachmentLoadOp::eDontCare,
            vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined,
            colorFinalLayout
        );

        vk::AttachmentDescription depthAttachment(
            {},
            depthFormat_,
            vk::SampleCountFlagBits::e1,
            vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eDontCare,
            vk::AttachmentLoadOp::eDontCare,
            vk::AttachmentStoreOp::eDontCare,
            vk::ImageLayout::eUndefined,
            vk::ImageLayout::eDepthStencilAttachmentOptimal
        );

        vk::AttachmentReference colorRef(0, vk::ImageLayout::eColorAttachmentOptimal);
        vk::AttachmentReference depthRef(1, vk::ImageLayout::eDepthStencilAttachmentOptimal);

        vk::SubpassDescription subpass(
            {},
            vk::PipelineBindPoint::eGraphics,
            0, nullptr,
            1, &colorRef,
            nullptr,
            &depthRef
        );

        vk::SubpassDependency dependency(
            VK_SUBPASS_EXTERNAL,
            0,
            vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eEarlyFragmentTests,
            vk::PipelineStageFlagBits::eColorAttachmentOutput | vk::PipelineStageFlagBits::eEarlyFragmentTests,
            vk::AccessFlags{},
            vk::AccessFlagBits::eColorAttachmentWrite | vk::AccessFlagBits::eDepthStencilAttachmentWrite
        );

        std::array<vk::AttachmentDescription, 2> attachments = {colorAttachment, depthAttachment};
        vk::RenderPassCreateInfo rpInfo(
            {},
            static_cast<uint32_t>(attachments.size()), attachments.data(),
            1, &subpass,
            1, &dependency
        );
        renderPass_ = device_.createRenderPass(rpInfo);
    }

    void createGraphicsPipelines() {
        vk::ShaderModule vertModule = device_.createShaderModule(
            vk::ShaderModuleCreateInfo({}, sizeof(kVertShaderSpirv), kVertShaderSpirv)
        );
        vk::ShaderModule fragModule = device_.createShaderModule(
            vk::ShaderModuleCreateInfo({}, sizeof(kFragShaderSpirv), kFragShaderSpirv)
        );
        vk::ShaderModule fsVertModule = device_.createShaderModule(
            vk::ShaderModuleCreateInfo({}, sizeof(kFullscreenVertShaderSpirv), kFullscreenVertShaderSpirv)
        );
        vk::ShaderModule copyFragModule = device_.createShaderModule(
            vk::ShaderModuleCreateInfo({}, sizeof(kCopyFragShaderSpirv), kCopyFragShaderSpirv)
        );
        vk::ShaderModule frostedFragModule = device_.createShaderModule(
            vk::ShaderModuleCreateInfo({}, sizeof(kFrostedFragShaderSpirv), kFrostedFragShaderSpirv)
        );

        std::array<vk::PipelineShaderStageCreateInfo, 2> solidStages = {
            vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eVertex, vertModule, "main"),
            vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eFragment, fragModule, "main")
        };
        std::array<vk::PipelineShaderStageCreateInfo, 2> copyStages = {
            vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eVertex, fsVertModule, "main"),
            vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eFragment, copyFragModule, "main")
        };
        std::array<vk::PipelineShaderStageCreateInfo, 2> frostedStages = {
            vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eVertex, vertModule, "main"),
            vk::PipelineShaderStageCreateInfo({}, vk::ShaderStageFlagBits::eFragment, frostedFragModule, "main")
        };

        auto bindingDesc = Vertex::getBindingDescription();
        auto attrDescs = Vertex::getAttributeDescriptions();
        vk::PipelineVertexInputStateCreateInfo vertexInput(
            {},
            1, &bindingDesc,
            static_cast<uint32_t>(attrDescs.size()), attrDescs.data()
        );
        vk::PipelineVertexInputStateCreateInfo emptyVertexInput{};

        vk::PipelineInputAssemblyStateCreateInfo lineAssembly(
            {}, vk::PrimitiveTopology::eLineStrip, VK_FALSE
        );
        vk::PipelineInputAssemblyStateCreateInfo triangleAssembly(
            {}, vk::PrimitiveTopology::eTriangleList, VK_FALSE
        );

        vk::PipelineViewportStateCreateInfo viewportState({}, 1, nullptr, 1, nullptr);

        vk::PipelineRasterizationStateCreateInfo wireframeRasterizer(
            {},
            VK_FALSE,
            VK_FALSE,
            vk::PolygonMode::eFill,
            vk::CullModeFlagBits::eNone,
            vk::FrontFace::eClockwise,
            VK_FALSE, 0.0f, 0.0f, 0.0f,
            wireframeLineWidth_
        );

        vk::PipelineRasterizationStateCreateInfo fillRasterizer(
            {},
            VK_FALSE,
            VK_FALSE,
            vk::PolygonMode::eFill,
            vk::CullModeFlagBits::eNone,
            vk::FrontFace::eClockwise,
            VK_FALSE, 0.0f, 0.0f, 0.0f,
            1.0f
        );

        vk::PipelineMultisampleStateCreateInfo multisampling(
            {}, vk::SampleCountFlagBits::e1, VK_FALSE
        );

        std::array<vk::DynamicState, 2> dynamicStates = {
            vk::DynamicState::eViewport,
            vk::DynamicState::eScissor
        };
        vk::PipelineDynamicStateCreateInfo dynamicState(
            {}, static_cast<uint32_t>(dynamicStates.size()), dynamicStates.data()
        );

        vk::PushConstantRange pushRange(
            vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
            0,
            sizeof(PushConstants)
        );
        vk::PipelineLayoutCreateInfo layoutInfo({}, 1, &descriptorSetLayout_, 1, &pushRange);
        pipelineLayout_ = device_.createPipelineLayout(layoutInfo);

        const vk::ColorComponentFlags allChannels =
            vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
            vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;

        vk::PipelineColorBlendAttachmentState opaqueBlendAttach{};
        opaqueBlendAttach.blendEnable = VK_FALSE;
        opaqueBlendAttach.colorWriteMask = allChannels;
        vk::PipelineColorBlendStateCreateInfo opaqueBlending(
            {}, VK_FALSE, vk::LogicOp::eCopy, 1, &opaqueBlendAttach
        );

        vk::PipelineColorBlendAttachmentState alphaBlendAttach(
            VK_TRUE,
            vk::BlendFactor::eSrcAlpha,
            vk::BlendFactor::eOneMinusSrcAlpha,
            vk::BlendOp::eAdd,
            vk::BlendFactor::eOne,
            vk::BlendFactor::eOneMinusSrcAlpha,
            vk::BlendOp::eAdd,
            allChannels
        );
        vk::PipelineColorBlendStateCreateInfo alphaBlending(
            {}, VK_FALSE, vk::LogicOp::eCopy, 1, &alphaBlendAttach
        );

        vk::PipelineDepthStencilStateCreateInfo noDepth(
            {}, VK_FALSE, VK_FALSE, vk::CompareOp::eAlways, VK_FALSE, VK_FALSE
        );
        vk::PipelineDepthStencilStateCreateInfo readOnlyDepth(
            {}, VK_TRUE, VK_FALSE, vk::CompareOp::eLess, VK_FALSE, VK_FALSE
        );

        // 1) Passe 1: letra "F" nitida em wireframe no bgRenderPass_ (sem depth attachment)
        vk::GraphicsPipelineCreateInfo wireframeInfo(
            {},
            static_cast<uint32_t>(solidStages.size()), solidStages.data(),
            &vertexInput,
            &lineAssembly,
            nullptr,
            &viewportState,
            &wireframeRasterizer,
            &multisampling,
            nullptr,
            &opaqueBlending,
            &dynamicState,
            pipelineLayout_,
            bgRenderPass_,
            0
        );
        wireframePipeline_ = device_.createGraphicsPipeline(nullptr, wireframeInfo).value;

        // 2) Passe 2a: copia bgTex nitida para a tela
        vk::GraphicsPipelineCreateInfo copyInfo(
            {},
            static_cast<uint32_t>(copyStages.size()), copyStages.data(),
            &emptyVertexInput,
            &triangleAssembly,
            nullptr,
            &viewportState,
            &fillRasterizer,
            &multisampling,
            &noDepth,
            &opaqueBlending,
            &dynamicState,
            pipelineLayout_,
            renderPass_,
            0
        );
        bgCopyPipeline_ = device_.createGraphicsPipeline(nullptr, copyInfo).value;

        // 3) Passe 2b: triangulo com vidro fosco (Gaussian blur 11x11 sobre bgTex + baixa opacidade)
        vk::GraphicsPipelineCreateInfo frostedInfo(
            {},
            static_cast<uint32_t>(frostedStages.size()), frostedStages.data(),
            &vertexInput,
            &triangleAssembly,
            nullptr,
            &viewportState,
            &fillRasterizer,
            &multisampling,
            &readOnlyDepth,
            &opaqueBlending,
            &dynamicState,
            pipelineLayout_,
            renderPass_,
            0
        );
        frostedTrianglePipeline_ = device_.createGraphicsPipeline(nullptr, frostedInfo).value;

        // 4) Passe 2c: contorno wireframe RGB ao redor do triangulo
        vk::GraphicsPipelineCreateInfo edgeInfo(
            {},
            static_cast<uint32_t>(solidStages.size()), solidStages.data(),
            &vertexInput,
            &lineAssembly,
            nullptr,
            &viewportState,
            &wireframeRasterizer,
            &multisampling,
            &readOnlyDepth,
            &alphaBlending,
            &dynamicState,
            pipelineLayout_,
            renderPass_,
            0
        );
        transparentLinePipeline_ = device_.createGraphicsPipeline(nullptr, edgeInfo).value;

        device_.destroyShaderModule(frostedFragModule);
        device_.destroyShaderModule(copyFragModule);
        device_.destroyShaderModule(fsVertModule);
        device_.destroyShaderModule(fragModule);
        device_.destroyShaderModule(vertModule);
    }

    void createDepthResources() {
        depthResource_ = createImageResource(
            physicalDevice_,
            device_,
            extent_.width,
            extent_.height,
            depthFormat_,
            vk::ImageUsageFlagBits::eDepthStencilAttachment,
            vk::ImageAspectFlagBits::eDepth
        );
    }

    void createSwapchainFramebuffers() {
        swapchainFramebuffers_.resize(swapchainImageViews_.size());
        for (size_t i = 0; i < swapchainImageViews_.size(); ++i) {
            std::array<vk::ImageView, 2> attachments = {
                swapchainImageViews_[i],
                depthResource_.view
            };
            vk::FramebufferCreateInfo fbInfo(
                {},
                renderPass_,
                static_cast<uint32_t>(attachments.size()), attachments.data(),
                extent_.width,
                extent_.height,
                1
            );
            swapchainFramebuffers_[i] = device_.createFramebuffer(fbInfo);
        }
    }

    void createOffscreenTargets() {
        offscreenColor_ = createImageResource(
            physicalDevice_,
            device_,
            extent_.width,
            extent_.height,
            colorFormat_,
            vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc,
            vk::ImageAspectFlagBits::eColor
        );
        createDepthResources();

        std::array<vk::ImageView, 2> attachments = {
            offscreenColor_.view,
            depthResource_.view
        };
        vk::FramebufferCreateInfo fbInfo(
            {},
            renderPass_,
            static_cast<uint32_t>(attachments.size()), attachments.data(),
            extent_.width,
            extent_.height,
            1
        );
        offscreenFramebuffer_ = device_.createFramebuffer(fbInfo);
    }

    void createCommandPool() {
        vk::CommandPoolCreateInfo poolInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
            queueIndices_.graphicsFamily.value()
        );
        commandPool_ = device_.createCommandPool(poolInfo);
    }

    void createVertexBuffer() {
        scene_ = buildSceneGeometry();
        vk::DeviceSize bufferSize = sizeof(Vertex) * scene_.vertices.size();

        vk::BufferCreateInfo bufferInfo(
            {}, bufferSize, vk::BufferUsageFlagBits::eVertexBuffer, vk::SharingMode::eExclusive
        );
        vertexBuffer_ = device_.createBuffer(bufferInfo);

        vk::MemoryRequirements memReqs = device_.getBufferMemoryRequirements(vertexBuffer_);
        uint32_t memType = findMemoryType(
            physicalDevice_,
            memReqs.memoryTypeBits,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
        );
        vertexBufferMemory_ = device_.allocateMemory(vk::MemoryAllocateInfo(memReqs.size, memType));
        device_.bindBufferMemory(vertexBuffer_, vertexBufferMemory_, 0);

        void* data = device_.mapMemory(vertexBufferMemory_, 0, bufferSize);
        std::memcpy(data, scene_.vertices.data(), static_cast<size_t>(bufferSize));
        device_.unmapMemory(vertexBufferMemory_);
    }

    void createCommandBuffers() {
        uint32_t count = headless_ ? 1u : static_cast<uint32_t>(kMaxFramesInFlight);
        vk::CommandBufferAllocateInfo allocInfo(commandPool_, vk::CommandBufferLevel::ePrimary, count);
        commandBuffers_ = device_.allocateCommandBuffers(allocInfo);
    }

    void createSyncObjects() {
        imageAvailableSemaphores_.resize(kMaxFramesInFlight);
        inFlightFences_.resize(kMaxFramesInFlight);
        for (int i = 0; i < kMaxFramesInFlight; ++i) {
            imageAvailableSemaphores_[i] = device_.createSemaphore({});
            inFlightFences_[i] = device_.createFence(vk::FenceCreateInfo(vk::FenceCreateFlagBits::eSignaled));
        }

        renderFinishedSemaphores_.resize(swapchainImages_.size());
        for (size_t i = 0; i < swapchainImages_.size(); ++i) {
            renderFinishedSemaphores_[i] = device_.createSemaphore({});
        }
    }

    void recordSceneDraw(vk::CommandBuffer cmd, vk::Framebuffer framebuffer, size_t frameIdx) {
        vk::Viewport viewport(
            0.0f, 0.0f,
            static_cast<float>(extent_.width),
            static_cast<float>(extent_.height),
            0.0f, 1.0f
        );
        vk::Rect2D scissor({0, 0}, extent_);
        PushConstants pc{
            static_cast<float>(extent_.width) / static_cast<float>(std::max(extent_.height, 1u)),
            static_cast<float>(std::max(extent_.width, 1u)),
            static_cast<float>(std::max(extent_.height, 1u))
        };
        vk::DeviceSize offsets[] = {0};

        // --------------------------------------------------------------------
        // PASSE 1: Renderiza fundo + letra "F" nitida em wireframe para bgTex
        // --------------------------------------------------------------------
        vk::ClearValue bgClear(vk::ClearColorValue(std::array<float, 4>{0.015f, 0.018f, 0.032f, 1.0f}));
        vk::RenderPassBeginInfo bgBegin(
            bgRenderPass_,
            bgFramebuffers_[frameIdx],
            vk::Rect2D({0, 0}, extent_),
            1,
            &bgClear
        );
        cmd.beginRenderPass(bgBegin, vk::SubpassContents::eInline);
        cmd.setViewport(0, 1, &viewport);
        cmd.setScissor(0, 1, &scissor);
        cmd.pushConstants(
            pipelineLayout_,
            vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
            0, sizeof(PushConstants), &pc
        );
        cmd.bindVertexBuffers(0, 1, &vertexBuffer_, offsets);
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, wireframePipeline_);
        cmd.draw(scene_.letterFVertexCount, 1, 0, 0);
        cmd.endRenderPass();

        // --------------------------------------------------------------------
        // PASSE 2: Compoe fundo nitido + triangulo com vidro fosco (blur) + bordas
        // --------------------------------------------------------------------
        std::array<vk::ClearValue, 2> clearValues{};
        clearValues[0].color = vk::ClearColorValue(std::array<float, 4>{0.015f, 0.018f, 0.032f, 1.0f});
        clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.0f, 0);

        vk::RenderPassBeginInfo rpBegin(
            renderPass_,
            framebuffer,
            vk::Rect2D({0, 0}, extent_),
            static_cast<uint32_t>(clearValues.size()),
            clearValues.data()
        );
        cmd.beginRenderPass(rpBegin, vk::SubpassContents::eInline);
        cmd.setViewport(0, 1, &viewport);
        cmd.setScissor(0, 1, &scissor);
        cmd.pushConstants(
            pipelineLayout_,
            vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
            0, sizeof(PushConstants), &pc
        );
        cmd.bindDescriptorSets(
            vk::PipelineBindPoint::eGraphics, pipelineLayout_, 0, 1, &bgDescriptorSets_[frameIdx], 0, nullptr
        );

        // Passo 2a: copia bgTex nitida para toda a tela
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, bgCopyPipeline_);
        cmd.draw(3, 1, 0, 0);

        // Passo 2b: desenha o triangulo aplicando desfoque Gaussiano 11x11 sobre bgTex + baixa opacidade
        cmd.bindVertexBuffers(0, 1, &vertexBuffer_, offsets);
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, frostedTrianglePipeline_);
        cmd.draw(scene_.triangleFillVertexCount, 1, scene_.triangleFillOffset, 0);

        // Passo 2c: desenha as arestas wireframe RGB ao redor do triangulo
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, transparentLinePipeline_);
        cmd.draw(scene_.triangleEdgeVertexCount, 1, scene_.triangleEdgeOffset, 0);

        cmd.endRenderPass();
    }

    void cleanupSwapchain() {
        destroyBgTargets();

        for (auto fb : swapchainFramebuffers_) {
            device_.destroyFramebuffer(fb);
        }
        swapchainFramebuffers_.clear();

        depthResource_.destroy(device_);

        for (auto view : swapchainImageViews_) {
            device_.destroyImageView(view);
        }
        swapchainImageViews_.clear();

        if (swapchain_) {
            device_.destroySwapchainKHR(swapchain_);
            swapchain_ = nullptr;
        }
    }

    void recreateSwapchain() {
        int w = 0;
        int h = 0;
        SDL_GetWindowSizeInPixels(window_, &w, &h);
        while (w == 0 || h == 0) {
            SDL_Event ev;
            SDL_WaitEvent(&ev);
            if (ev.type == SDL_EVENT_QUIT) {
                return;
            }
            SDL_GetWindowSizeInPixels(window_, &w, &h);
        }

        device_.waitIdle();
        cleanupSwapchain();

        createSwapchain();
        createSwapchainImageViews();
        createBgTargets();
        createDepthResources();
        createSwapchainFramebuffers();

        if (renderFinishedSemaphores_.size() != swapchainImages_.size()) {
            for (auto sem : renderFinishedSemaphores_) {
                device_.destroySemaphore(sem);
            }
            renderFinishedSemaphores_.resize(swapchainImages_.size());
            for (size_t i = 0; i < swapchainImages_.size(); ++i) {
                renderFinishedSemaphores_[i] = device_.createSemaphore({});
            }
        }
    }

    void drawFrame() {
        (void)device_.waitForFences(1, &inFlightFences_[currentFrame_], VK_TRUE, UINT64_MAX);

        uint32_t imageIndex = 0;
        try {
            auto acquired = device_.acquireNextImageKHR(
                swapchain_, UINT64_MAX, imageAvailableSemaphores_[currentFrame_], nullptr
            );
            imageIndex = acquired.value;
        } catch (const vk::OutOfDateKHRError&) {
            recreateSwapchain();
            return;
        }

        (void)device_.resetFences(1, &inFlightFences_[currentFrame_]);

        vk::CommandBuffer cmd = commandBuffers_[currentFrame_];
        cmd.reset();
        cmd.begin(vk::CommandBufferBeginInfo{});
        recordSceneDraw(cmd, swapchainFramebuffers_[imageIndex], currentFrame_);
        cmd.end();

        vk::PipelineStageFlags waitStages[] = {vk::PipelineStageFlagBits::eColorAttachmentOutput};
        vk::SubmitInfo submitInfo(
            1, &imageAvailableSemaphores_[currentFrame_],
            waitStages,
            1, &cmd,
            1, &renderFinishedSemaphores_[imageIndex]
        );
        graphicsQueue_.submit(submitInfo, inFlightFences_[currentFrame_]);

        vk::PresentInfoKHR presentInfo(
            1, &renderFinishedSemaphores_[imageIndex],
            1, &swapchain_,
            &imageIndex
        );

        bool needsRecreate = false;
        try {
            vk::Result res = presentQueue_.presentKHR(presentInfo);
            if (res == vk::Result::eSuboptimalKHR) {
                needsRecreate = true;
            }
        } catch (const vk::OutOfDateKHRError&) {
            needsRecreate = true;
        }

        if (needsRecreate || framebufferResized_) {
            framebufferResized_ = false;
            recreateSwapchain();
        }

        currentFrame_ = (currentFrame_ + 1) % kMaxFramesInFlight;
    }

    void mainLoop() {
        std::cout << "[Vulkan] Janela aberta. Pressione ESC ou Q para sair.\n";
        bool running = true;
        while (running) {
            SDL_Event ev;
            while (SDL_PollEvent(&ev)) {
                if (ev.type == SDL_EVENT_QUIT) {
                    running = false;
                } else if (ev.type == SDL_EVENT_KEY_DOWN &&
                           (ev.key.key == SDLK_ESCAPE || ev.key.key == SDLK_Q)) {
                    running = false;
                } else if (ev.type == SDL_EVENT_WINDOW_RESIZED ||
                           ev.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) {
                    framebufferResized_ = true;
                }
            }
            if (running) {
                drawFrame();
            }
        }
        device_.waitIdle();
    }

    void renderOffscreenAndSavePpm() {
        vk::DeviceSize stagingSize = static_cast<vk::DeviceSize>(extent_.width) * extent_.height * 4;
        vk::Buffer stagingBuffer = device_.createBuffer(
            vk::BufferCreateInfo({}, stagingSize, vk::BufferUsageFlagBits::eTransferDst, vk::SharingMode::eExclusive)
        );
        vk::MemoryRequirements memReqs = device_.getBufferMemoryRequirements(stagingBuffer);
        uint32_t memType = findMemoryType(
            physicalDevice_,
            memReqs.memoryTypeBits,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent
        );
        vk::DeviceMemory stagingMemory = device_.allocateMemory(vk::MemoryAllocateInfo(memReqs.size, memType));
        device_.bindBufferMemory(stagingBuffer, stagingMemory, 0);

        vk::CommandBuffer cmd = commandBuffers_[0];
        cmd.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
        recordSceneDraw(cmd, offscreenFramebuffer_, 0);

        // O renderPass ja finalizou a imagem em eTransferSrcOptimal; basta garantir visibilidade da escrita.
        vk::ImageMemoryBarrier barrier(
            vk::AccessFlagBits::eColorAttachmentWrite,
            vk::AccessFlagBits::eTransferRead,
            vk::ImageLayout::eTransferSrcOptimal,
            vk::ImageLayout::eTransferSrcOptimal,
            VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED,
            offscreenColor_.image,
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1)
        );
        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eColorAttachmentOutput,
            vk::PipelineStageFlagBits::eTransfer,
            {},
            0, nullptr,
            0, nullptr,
            1, &barrier
        );

        vk::BufferImageCopy region(
            0, 0, 0,
            vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0, 1),
            vk::Offset3D(0, 0, 0),
            vk::Extent3D(extent_.width, extent_.height, 1)
        );
        cmd.copyImageToBuffer(offscreenColor_.image, vk::ImageLayout::eTransferSrcOptimal, stagingBuffer, 1, &region);
        cmd.end();

        vk::Fence fence = device_.createFence({});
        vk::SubmitInfo submitInfo(0, nullptr, nullptr, 1, &cmd);
        graphicsQueue_.submit(submitInfo, fence);
        (void)device_.waitForFences(1, &fence, VK_TRUE, UINT64_MAX);
        device_.destroyFence(fence);

        const auto* pixels = static_cast<const uint8_t*>(device_.mapMemory(stagingMemory, 0, stagingSize));
        std::ofstream out(screenshotPath_, std::ios::binary);
        if (!out) {
            device_.unmapMemory(stagingMemory);
            device_.destroyBuffer(stagingBuffer);
            device_.freeMemory(stagingMemory);
            throw std::runtime_error("Falha ao abrir arquivo de saida: " + screenshotPath_);
        }

        out << "P6\n" << extent_.width << " " << extent_.height << "\n255\n";
        std::vector<uint8_t> rgbRow(extent_.width * 3);
        for (uint32_t y = 0; y < extent_.height; ++y) {
            const uint8_t* srcRow = pixels + static_cast<size_t>(y) * extent_.width * 4;
            for (uint32_t x = 0; x < extent_.width; ++x) {
                rgbRow[x * 3 + 0] = srcRow[x * 4 + 0];
                rgbRow[x * 3 + 1] = srcRow[x * 4 + 1];
                rgbRow[x * 3 + 2] = srcRow[x * 4 + 2];
            }
            out.write(reinterpret_cast<const char*>(rgbRow.data()), static_cast<std::streamsize>(rgbRow.size()));
        }
        out.close();

        device_.unmapMemory(stagingMemory);
        device_.destroyBuffer(stagingBuffer);
        device_.freeMemory(stagingMemory);
        std::cout << "[Vulkan] Quadro renderizado offscreen salvo em: " << screenshotPath_ << "\n";
    }

    void cleanup() {
        if (device_) {
            device_.waitIdle();

            for (auto sem : renderFinishedSemaphores_) device_.destroySemaphore(sem);
            for (auto sem : imageAvailableSemaphores_) device_.destroySemaphore(sem);
            for (auto fence : inFlightFences_)         device_.destroyFence(fence);

            if (headless_) {
                destroyBgTargets();
                if (offscreenFramebuffer_) device_.destroyFramebuffer(offscreenFramebuffer_);
                offscreenColor_.destroy(device_);
                depthResource_.destroy(device_);
            } else {
                cleanupSwapchain();
            }

            if (vertexBuffer_)            device_.destroyBuffer(vertexBuffer_);
            if (vertexBufferMemory_)      device_.freeMemory(vertexBufferMemory_);
            if (commandPool_)             device_.destroyCommandPool(commandPool_);
            if (transparentLinePipeline_) device_.destroyPipeline(transparentLinePipeline_);
            if (frostedTrianglePipeline_) device_.destroyPipeline(frostedTrianglePipeline_);
            if (bgCopyPipeline_)          device_.destroyPipeline(bgCopyPipeline_);
            if (wireframePipeline_)       device_.destroyPipeline(wireframePipeline_);
            if (pipelineLayout_)          device_.destroyPipelineLayout(pipelineLayout_);
            if (descriptorPool_)          device_.destroyDescriptorPool(descriptorPool_);
            if (descriptorSetLayout_)     device_.destroyDescriptorSetLayout(descriptorSetLayout_);
            if (bgSampler_)               device_.destroySampler(bgSampler_);
            if (bgRenderPass_)            device_.destroyRenderPass(bgRenderPass_);
            if (renderPass_)              device_.destroyRenderPass(renderPass_);
            device_.destroy();
        }

        if (surface_) {
            SDL_Vulkan_DestroySurface(static_cast<VkInstance>(instance_), static_cast<VkSurfaceKHR>(surface_), nullptr);
            surface_ = nullptr;
        }
        if (instance_) {
            instance_.destroy();
        }
        if (window_) {
            SDL_DestroyWindow(window_);
            window_ = nullptr;
        }
        if (sdlInitialized_) {
            SDL_Quit();
            sdlInitialized_ = false;
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    bool enableValidation = false;
    std::string screenshotPath;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--validate") {
            enableValidation = true;
        } else if (arg == "--screenshot" && i + 1 < argc) {
            screenshotPath = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Uso: " << argv[0] << " [--validate] [--screenshot saida.ppm]\n";
            return 0;
        }
    }

    try {
        HelloTriangleApp app(enableValidation, screenshotPath);
        app.run();
    } catch (const std::exception& err) {
        std::cerr << "Erro: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
