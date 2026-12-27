cmake_minimum_required(VERSION 3.24)
project(RescueKV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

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

# ---- CPU reference -------------------------------------------------------------------
add_library(rescuekv_ref STATIC
  src/ref/quant_ref.cpp
  src/ref/cache_ref.cpp)
target_include_directories(rescuekv_ref PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/shaders)

# ---- Engine --------------------------------------------------------------------------
add_library(rescuekv_core STATIC
  src/device.cpp
  src/allocator.cpp
  src/gguf.cpp
  src/tokenizer.cpp
  src/kv_cache.cpp
  src/qwen3.cpp
  src/sampler.cpp)
target_include_directories(rescuekv_core PUBLIC ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/shaders)
target_include_directories(rescuekv_core SYSTEM PUBLIC ${METAL_CPP_DIR})
target_compile_definitions(rescuekv_core PUBLIC RESCUEKV_METALLIB="${METALLIB}")
target_link_libraries(rescuekv_core PUBLIC rescuekv_ref
  "-framework Metal" "-framework Foundation" "-framework QuartzCore")
add_dependencies(rescuekv_core shaders)

add_executable(rescuekv src/main.cpp)
target_link_libraries(rescuekv PRIVATE rescuekv_core)

# ---- Tests ---------------------------------------------------------------------------
add_executable(rescuekv_tests
  tests/runner.cpp
  tests/ollama.cpp
  src/ref/model_ref.cpp
  tests/test_ref.cpp
  tests/test_metal_base.cpp
  tests/test_model.cpp
  tests/test_ollama.cpp
  tests/test_probe.cpp
  tests/test_append_seal.cpp
  tests/test_attn.cpp)
target_link_libraries(rescuekv_tests PRIVATE rescuekv_core)

# ---- Benchmarks and evaluation ----------------------------------------------------------
add_library(rescuekv_bench STATIC bench/bench_util.cpp)
target_link_libraries(rescuekv_bench PUBLIC rescuekv_core)
target_include_directories(rescuekv_bench PUBLIC ${CMAKE_SOURCE_DIR}/bench)

add_executable(rescuekv_probe bench/probe.cpp)
target_link_libraries(rescuekv_probe PRIVATE rescuekv_bench)

add_executable(rescuekv_kernels bench/kernels.cpp)
target_link_libraries(rescuekv_kernels PRIVATE rescuekv_bench)

add_executable(rescuekv_eval bench/eval.cpp)
target_link_libraries(rescuekv_eval PRIVATE rescuekv_bench)
