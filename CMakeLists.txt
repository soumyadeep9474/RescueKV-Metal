cmake_minimum_required(VERSION 3.24)
project(RescueKV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)
# Test output and binaries name source files from the repository's root, not
# by the folder it was cloned into.
add_compile_options(-ffile-prefix-map=${CMAKE_SOURCE_DIR}/=)

# Everything that needs no GPU (the GGUF parser, tokenizer, sampler, rescue
# policy, command line and CPU reference) builds and is tested on any machine
# with a C++20 compiler. Without a Mac, or with this option, nothing else is built.
if(APPLE)
  option(RESCUEKV_PORTABLE "Build only the parts that need no Metal, and their tests" OFF)
else()
  set(RESCUEKV_PORTABLE ON)
endif()
option(RESCUEKV_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(RESCUEKV_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

# ---- Portable part: no Metal, no Apple framework --------------------------------------
add_library(rescuekv_portable STATIC
  src/cache_config.cpp
  src/cache_file.cpp
  src/chat.cpp
  src/gguf.cpp
  src/key_balance.cpp
  src/nfc.cpp
  src/options.cpp
  src/planes.cpp
  src/qwen3_config.cpp
  src/rope_mean.cpp
  src/sampler.cpp
  src/tokenizer.cpp
  src/ref/cache_ref.cpp
  src/ref/mean_ref.cpp
  src/ref/model_ref.cpp
  src/ref/quant_ref.cpp)
target_include_directories(rescuekv_portable PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/shaders)

# Result files, arguments, scoring and statistics of the benchmark programs.
add_library(rescuekv_benchutil STATIC
  bench/bench_util.cpp
  bench/lab_profile.cpp
  bench/questions.cpp
  bench/stats.cpp)
target_link_libraries(rescuekv_benchutil PUBLIC rescuekv_portable)
target_include_directories(rescuekv_benchutil PUBLIC ${CMAKE_SOURCE_DIR}/bench)

set(PORTABLE_TESTS
  tests/runner.cpp
  tests/fuzz.cpp
  tests/test_ref.cpp
  tests/test_balance.cpp
  tests/test_rope_mean.cpp
  tests/test_gguf.cpp
  tests/test_tokenizer.cpp
  tests/test_policy.cpp
  tests/test_options.cpp
  tests/test_cache_file.cpp
  tests/test_bench.cpp
  tests/test_lab_profile.cpp
  tests/test_planes.cpp
  tests/test_questions.cpp
  tests/test_stats.cpp)
add_executable(rescuekv_portable_tests ${PORTABLE_TESTS})
target_link_libraries(rescuekv_portable_tests PRIVATE rescuekv_benchutil)

if(RESCUEKV_PORTABLE)
  message(STATUS "Portable build: no engine, no GPU tests")
  return()
endif()

# ---- metal-cpp (header only; used in place) -------------------------------------
set(METAL_CPP_DIR "" CACHE PATH "Directory that contains Metal/Metal.hpp")
if(NOT EXISTS "${METAL_CPP_DIR}/Metal/Metal.hpp")
  message(FATAL_ERROR "Pass -DMETAL_CPP_DIR=<directory containing Metal/Metal.hpp> (scripts/preflight.sh prints it)")
endif()

# ---- Metal shading language version: the newest that compiles -------------------
set(MSL_STD "" CACHE STRING "Metal shading language standard, e.g. metal4.1 (empty: newest that compiles)")
if(NOT MSL_STD)
  file(WRITE ${CMAKE_BINARY_DIR}/msl_probe.metal
    "#include <metal_stdlib>\nkernel void k(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = i; }\n")
  foreach(v metal4.1 metal4.0 metal3.2)
    execute_process(
      COMMAND xcrun -sdk macosx metal -std=${v} -c ${CMAKE_BINARY_DIR}/msl_probe.metal -o ${CMAKE_BINARY_DIR}/msl_probe.air
      RESULT_VARIABLE msl_rc OUTPUT_QUIET ERROR_QUIET)
    if(msl_rc EQUAL 0)
      set(MSL_STD ${v} CACHE STRING "Metal shading language standard" FORCE)
      break()
    endif()
  endforeach()
  if(NOT MSL_STD)
    message(FATAL_ERROR "No Metal shading language version compiles; run: xcodebuild -downloadComponent MetalToolchain")
  endif()
endif()
message(STATUS "Metal shading language: ${MSL_STD}")

# ---- Shaders -> rescuekv.metallib ---------------------------------------------------
file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/shaders/*.metal)
file(GLOB SHADER_HEADERS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/shaders/*.h)
set(METALLIB ${CMAKE_BINARY_DIR}/rescuekv.metallib)
set(AIR_FILES)
foreach(src ${SHADER_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  set(air ${CMAKE_BINARY_DIR}/air/${name}.air)
  add_custom_command(
    OUTPUT ${air}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/air
    COMMAND xcrun -sdk macosx metal -std=${MSL_STD} -fno-fast-math -Wall -Wextra
            -I ${CMAKE_SOURCE_DIR}/shaders -c ${src} -o ${air}
    DEPENDS ${src} ${SHADER_HEADERS}
    COMMENT "Compiling ${name}.metal"
    VERBATIM)
  list(APPEND AIR_FILES ${air})
endforeach()
add_custom_command(
  OUTPUT ${METALLIB}
  COMMAND xcrun -sdk macosx metallib ${AIR_FILES} -o ${METALLIB}
  DEPENDS ${AIR_FILES}
  COMMENT "Linking rescuekv.metallib"
  VERBATIM)
add_custom_target(shaders ALL DEPENDS ${METALLIB})

# ---- Engine --------------------------------------------------------------------------
add_library(rescuekv_core STATIC
  src/device.cpp
  src/allocator.cpp
  src/weights.cpp
  src/kv_cache.cpp
  src/saved_cache.cpp
  src/speculative.cpp
  src/qwen3.cpp)
target_include_directories(rescuekv_core SYSTEM PUBLIC ${METAL_CPP_DIR})
target_compile_definitions(rescuekv_core PUBLIC RESCUEKV_METALLIB="${METALLIB}")
target_link_libraries(rescuekv_core PUBLIC rescuekv_portable
  "-framework Metal" "-framework Foundation" "-framework QuartzCore")
add_dependencies(rescuekv_core shaders)

add_executable(rescuekv src/main.cpp)
target_link_libraries(rescuekv PRIVATE rescuekv_core)

# ---- Tests: the portable ones and the GPU ones ----------------------------------------
add_executable(rescuekv_tests
  ${PORTABLE_TESTS}
  tests/ollama.cpp
  tests/test_metal_base.cpp
  tests/test_model.cpp
  tests/test_ollama.cpp
  tests/test_probe.cpp
  tests/test_append_seal.cpp
  tests/test_attn.cpp
  tests/test_cache.cpp
  tests/test_cache_ops.cpp
  tests/test_saved_cache.cpp
  tests/test_speculative.cpp
  tests/test_lab_cache.cpp
  tests/test_machine.cpp)

# ---- Benchmarks and evaluation ----------------------------------------------------------
add_library(rescuekv_bench STATIC bench/gpu_meter.cpp bench/lab_cache.cpp bench/machine.cpp)
target_link_libraries(rescuekv_bench PUBLIC rescuekv_core rescuekv_benchutil "-framework IOKit" "-framework CoreFoundation")
target_link_libraries(rescuekv_tests PRIVATE rescuekv_bench)

add_executable(rescuekv_probe bench/probe.cpp)
target_link_libraries(rescuekv_probe PRIVATE rescuekv_bench)

add_executable(rescuekv_kernels bench/kernels.cpp)
target_link_libraries(rescuekv_kernels PRIVATE rescuekv_bench)

add_executable(rescuekv_eval bench/eval.cpp bench/evaluation.cpp bench/suite.cpp bench/compare.cpp)
target_link_libraries(rescuekv_eval PRIVATE rescuekv_bench)
