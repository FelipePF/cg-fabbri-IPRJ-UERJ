add_executable(hello hello-headless.cpp)
target_link_libraries(hello Vulkan::Vulkan)
# target_link_libraries(hello0 basics)

add_executable(hello-sum hello-sum.cpp)
target_link_libraries(hello-sum Vulkan::Vulkan)

find_package(SDL3 QUIET)
if(SDL3_FOUND)
  add_executable(hello-triangle hello-triangle.cpp)
  target_link_libraries(hello-triangle Vulkan::Vulkan SDL3::SDL3)
endif()
