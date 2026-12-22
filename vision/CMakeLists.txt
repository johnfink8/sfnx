cmake_minimum_required(VERSION 3.16)
project(sfnx_nano_vision LANGUAGES C CXX)

# Use the same support sources and ggml ABI as the Nano llama.cpp checkout.
# Build the patched mtmd copy into the executable so library search paths cannot replace it.
if(NOT EXISTS "${LLAMA_DIR}/src/llama-ext.h")
    message(FATAL_ERROR "Nano vision needs llama.cpp 3ea58b12 at LLAMA_DIR")
endif()
if(NOT DEFINED MTMD_DIR)
    set(MTMD_DIR "${CMAKE_BINARY_DIR}/mtmd")
endif()
if(NOT EXISTS "${MTMD_DIR}/mtmd-model.cpp")
    message(FATAL_ERROR "Missing staged mtmd sources at ${MTMD_DIR}; run vision/split/stage_mtmd.py first")
endif()
find_package(Threads REQUIRED)
set(vendor "${LLAMA_DIR}/vendor")
file(GLOB models CONFIGURE_DEPENDS "${MTMD_DIR}/models/*.cpp")
set(core
    "${MTMD_DIR}/mtmd.cpp"
    "${MTMD_DIR}/mtmd-audio.cpp"
    "${MTMD_DIR}/mtmd-graph.cpp"
    "${MTMD_DIR}/mtmd-helper.cpp"
    "${MTMD_DIR}/mtmd-helper-gen.cpp"
    "${MTMD_DIR}/mtmd-helper-video-ffmpeg.cpp"
    "${MTMD_DIR}/mtmd-image.cpp"
    "${MTMD_DIR}/mtmd-model.cpp"
    "${MTMD_DIR}/mtmd-subcontext.cpp")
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
target_include_directories(nano-vision-objects PRIVATE "${MTMD_DIR}" ${LLAMA_DIR}/include
    ${LLAMA_DIR}/ggml/include ${LLAMA_DIR}/src ${vendor} ${vendor}/hash)
set(lib "${LLAMA_DIR}/build/bin")
add_executable(sfnx-vision $<TARGET_OBJECTS:nano-vision-objects>)
target_link_libraries(sfnx-vision PRIVATE ${lib}/libllama.so ${lib}/libggml.so
    ${lib}/libggml-base.so ${lib}/libggml-cpu.so ${lib}/libggml-cuda.so Threads::Threads)
