cmake_minimum_required(VERSION 3.16)
project(sfnx_nano_vision LANGUAGES C CXX)

# Use the same support sources and ggml ABI as the Nano llama.cpp checkout.
# Build mtmd into the executable so library search paths cannot replace it.
if(NOT EXISTS "${LLAMA_DIR}/src/llama-ext.h")
    message(FATAL_ERROR "Nano vision needs llama.cpp 3ea58b12 at LLAMA_DIR")
endif()
find_package(Threads REQUIRED)
set(vendor "${LLAMA_DIR}/vendor")
file(GLOB models CONFIGURE_DEPENDS mtmd/models/*.cpp)
file(GLOB core CONFIGURE_DEPENDS mtmd/*.cpp)
set(support
    ${vendor}/hash/hash.cpp ${vendor}/hash/xxhash/xxhash.c
    ${vendor}/hash/sha1/sha1.c ${vendor}/hash/sha256/sha256.c
    ${vendor}/wuffs/wuffs-image.c ${vendor}/wuffs/wuffs-v0.4-impl.c)
add_library(nano-vision-objects OBJECT sfnx_vision.cpp ${core} ${models} ${support})
set_source_files_properties(${vendor}/hash/sha1/sha1.c PROPERTIES LANGUAGE CXX)
# As in upstream mtmd, group the small model implementations for compilation.
set_target_properties(nano-vision-objects PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE 16)
set_source_files_properties(sfnx_vision.cpp ${core} ${support} PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
target_compile_features(nano-vision-objects PRIVATE cxx_std_17 c_std_11)
target_compile_definitions(nano-vision-objects PRIVATE GGML_SHARED GGML_BACKEND_SHARED
    GGML_USE_CPU GGML_USE_CUDA LLAMA_SHARED _USE_MATH_DEFINES MTMD_VIDEO)
target_include_directories(nano-vision-objects PRIVATE mtmd ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/src ${vendor} ${vendor}/hash)
set(lib "${LLAMA_DIR}/build/bin")
add_executable(sfnx-vision $<TARGET_OBJECTS:nano-vision-objects>)
target_link_libraries(sfnx-vision PRIVATE ${lib}/libllama.so ${lib}/libggml.so
    ${lib}/libggml-base.so ${lib}/libggml-cpu.so ${lib}/libggml-cuda.so Threads::Threads)
