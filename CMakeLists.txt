cmake_minimum_required(VERSION 3.28)

# GPU architectures to build for (issue 18, docs/NOTES-18.md D7). CMAKE_CUDA_ARCHITECTURES, when given,
# wins. Else IMMERDINK_CUDA_ARCHS (a list in CMake's own notation: "89" = SASS + PTX, "90-real" = SASS
# only), else 89, the RTX 4090 the library is tuned on (DESIGN §4). With IMMERDINK_EMBED_PTX=OFF an entry
# without a suffix means SASS only: a GPU the build has no SASS for then fails at plan creation
# (NOT_SUPPORTED) instead of running recompiled code. The release recipe, every shipped card native:
#   -DIMMERDINK_CUDA_ARCHS="80-real;89;90-real;100-real;120-real"   (sm_80 SASS also runs on sm_86 cards; 100-real: the B200,
#   issue 109, needs nvcc >= 12.8. Plain 100 like plain 90: an arch-specific backend builds its own 100a-real / 90a-real object)
set(IMMERDINK_CUDA_ARCHS "" CACHE STRING "CUDA architectures (CMake list); empty: 89")
option(IMMERDINK_EMBED_PTX "Embed PTX for the architectures given without -real / -virtual" ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(IMMERDINK_CUDA_ARCHS)
    set(_imd_archs "")
    foreach(_a IN LISTS IMMERDINK_CUDA_ARCHS)
      if(NOT IMMERDINK_EMBED_PTX AND _a MATCHES "^[0-9]+[a-z]?$")
        list(APPEND _imd_archs "${_a}-real")
      else()
        list(APPEND _imd_archs "${_a}")
      endif()
    endforeach()
    set(CMAKE_CUDA_ARCHITECTURES "${_imd_archs}")
  else()
    if(IMMERDINK_EMBED_PTX)
      set(CMAKE_CUDA_ARCHITECTURES 89)       # RTX 4090 (sm_89) first: DESIGN §4; machine code and PTX
    else()
      set(CMAKE_CUDA_ARCHITECTURES 89-real)  # machine code only
    endif()
  endif()
endif()

# IMMERDINK_HOST_ONLY: build only libimmerdink_host (DESIGN §6a: lowering, legality and the
# memory model as a CUDA-free C ABI) and its CPU tests. Needs no CUDA toolkit, no nvcc and no
# CUTLASS; tests/check_host_cuda_free.sh builds the repository this way with nvcc off PATH.
option(IMMERDINK_HOST_ONLY "Build only the CUDA-free libimmerdink_host" OFF)

project(immerdink VERSION 0.0.0 LANGUAGES C CXX)
if(NOT IMMERDINK_HOST_ONLY)
  enable_language(CUDA)
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)  # CUTLASS 2.x translation units (DESIGN §4, PLAN M0)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(IMMERDINK_WERROR "Treat warnings in immerdink's own code as errors" OFF)
option(IMMERDINK_BUILD_TESTS "Build the tests (and the test-only hooks of src/test_hooks.cpp)" ON)
option(IMMERDINK_SEQ_TWINS "Compile the Q1 / F1 kernel twins of the pack and K5 kernels (issue 21: Q1 is reachable by the hooks only; F1 is the sm_90 default since R2, so OFF drops it there: the class default is masked to E1 + the limb CRT); OFF omits them: about half the kernel instances and SASS" ON)
set(IMMERDINK_K4_WGMMA AUTO CACHE STRING "Hopper (wgmma) K4 backend (issue 22, docs/NOTES-22.md): AUTO = built when nvcc >= 12.0, CUTLASS >= 3 and the architectures include 90, ON = built whatever the architectures, OFF = not built. Its kernels are sm_90a-only SASS in their own object library; no other kernel changes")
set_property(CACHE IMMERDINK_K4_WGMMA PROPERTY STRINGS AUTO ON OFF)
option(IMMERDINK_K4_TCGEN05 "B200 (tcgen05) K4 backend (issue 109, Step 5): sm_100a-only SASS in its own object library, run only when a test or benchmark forces it (no profitability rule: never chosen by itself). OFF by default; no other kernel changes" OFF)
set(IMMERDINK_KL_TIMERS 0 CACHE STRING "Issue 23 (docs/NOTES-23.md): clock64() section timers inside the KL pack kernel, read back by imd_test_kl_timers (needs IMMERDINK_BUILD_TESTS): 0 = off (default; no shipped kernel changes), 1 = sections, 2 = also the emit and store of the modulus loop separately (perturbs that loop). Diagnostic builds only")
set_property(CACHE IMMERDINK_KL_TIMERS PROPERTY STRINGS 0 1 2)
option(IMMERDINK_PROFILE "Benchmark-only per-phase event timing hooks (src/profile.hpp)" OFF)
option(IMMERDINK_SM75_TEST_BUILD "Test only (DESIGN 6h.7): build for compute capability 7.5 to run the correctness tests there; not a supported card" OFF)
set(IMMERDINK_CUTLASS_DIR "${PROJECT_SOURCE_DIR}/third_party/cutlass"
    CACHE PATH "CUTLASS v4.8.0 source tree (default: the git submodule)")

if(NOT IMMERDINK_HOST_ONLY)
  find_package(CUDAToolkit REQUIRED)
  include("${PROJECT_SOURCE_DIR}/src/k4/check_archs.cmake")
endif()
find_package(Python3 COMPONENTS Interpreter)

# --- Warnings ---------------------------------------------------------------------------
add_library(imd_warnings INTERFACE)
target_compile_options(imd_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:C,CXX>:-Wall -Wextra -Wpedantic -Wshadow>
  $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<BOOL:${IMMERDINK_WERROR}>>:-Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${IMMERDINK_WERROR}>>:-Werror=all-warnings>)

# --- Device constant tables (spec/params.py --emit-header) -------------------------------
# The committed include/immerdink/detail/constants.hpp lets the project build without
# Python. With Python the build regenerates the header into the build tree, which then
# shadows the committed copy, and the test `constants_header_current` fails if the two differ.
set(IMD_CONSTANTS_HEADER include/immerdink/detail/constants.hpp)
add_library(imd_constants INTERFACE)
if(Python3_FOUND)
  set(IMD_GENERATED_INCLUDE "${PROJECT_BINARY_DIR}/generated/include")
  add_custom_command(
    OUTPUT "${IMD_GENERATED_INCLUDE}/immerdink/detail/constants.hpp"
    COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/spec/params.py"
            --emit-header "${IMD_GENERATED_INCLUDE}/immerdink/detail/constants.hpp"
    DEPENDS "${PROJECT_SOURCE_DIR}/spec/params.py"
    COMMENT "Generating the device constant tables from spec/params.py"
    VERBATIM)
  add_custom_target(imd_constants_gen
    DEPENDS "${IMD_GENERATED_INCLUDE}/immerdink/detail/constants.hpp")
  target_include_directories(imd_constants BEFORE INTERFACE "${IMD_GENERATED_INCLUDE}")
  add_dependencies(imd_constants imd_constants_gen)
else()
  message(STATUS "Python3 not found: using the committed ${IMD_CONSTANTS_HEADER}")
endif()
target_include_directories(imd_constants INTERFACE "${PROJECT_SOURCE_DIR}/include")

# --- libimmerdink_host (CUDA-free; DESIGN §6a) ------------------------------------------
# The single implementation of argument checks, lowering, legality (§5, §3.2 RN acceptance)
# and the memory model (§4a, plan bytes), behind the C ABI of
# include/immerdink/immerdink_host.h (imd_workspace_size, imd_workspace_layout,
# imd_plan_bytes, imd_lowering, ...). Plain C++17: no CUDA headers, no CUDA libraries.
# libimmerdink links it and sizes its plans with it. Its internal C++ entry points
# (IMD_HOST_INTERNAL, src/host/export.hpp) are exported for libimmerdink and the tests only.
# v1.8 (§6c): the performance model (src/host/perf.cpp) and its shipped calibration.
add_library(immerdink_host SHARED
  src/host/index_map.cpp src/host/workspace.cpp src/host/analysis.cpp src/host/k4_config.cpp
  src/host/pack.cpp src/host/host_api.cpp src/host/perf.cpp src/host/accuracy.cpp
  src/host/k_hat.cpp src/host/device_class.cpp src/host/permute.cpp)
target_include_directories(immerdink_host PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
# DESIGN §6c.2: the shipped calibration file is embedded as a raw string literal (the file is
# the one source; editing it re-runs the configure step).
set(IMD_PERF_CALIB_DEFAULT "${PROJECT_SOURCE_DIR}/src/host/calib/rtx4090_sm89.calib")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${IMD_PERF_CALIB_DEFAULT}")
file(READ "${IMD_PERF_CALIB_DEFAULT}" IMD_PERF_CALIB_TEXT)
# Host API 10 (DESIGN §6c.3): every string value must fit its imd_perf_calib_t field, checked
# at configure time (else the embedded calibration would not parse at run time).
set(IMD_CALIB_FILE "${IMD_PERF_CALIB_DEFAULT}")
include("${PROJECT_SOURCE_DIR}/src/host/calib/check_strings.cmake")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated_perf/perf_calib_default.inc"
     CONTENT "// Generated by CMake from src/host/calib/rtx4090_sm89.calib (DESIGN §6c.2).\nconstexpr char kPerfCalibDefault[] = R\"IMDCALIB(@IMD_PERF_CALIB_TEXT@)IMDCALIB\";\n"
     @ONLY)
# DESIGN §6c.11: the H200 table, embedded and checked the same way (imd_perf_calib_for_device).
set(IMD_PERF_CALIB_H200 "${PROJECT_SOURCE_DIR}/src/host/calib/h200_sm90.calib")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${IMD_PERF_CALIB_H200}")
file(READ "${IMD_PERF_CALIB_H200}" IMD_PERF_CALIB_TEXT)
set(IMD_CALIB_FILE "${IMD_PERF_CALIB_H200}")
include("${PROJECT_SOURCE_DIR}/src/host/calib/check_strings.cmake")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated_perf/perf_calib_h200.inc"
     CONTENT "// Generated by CMake from src/host/calib/h200_sm90.calib (DESIGN §6c.11).\nconstexpr char kPerfCalibH200[] = R\"IMDCALIB(@IMD_PERF_CALIB_TEXT@)IMDCALIB\";\n"
     @ONLY)
# DESIGN §6c.11: the H100 table, the same way; imd_perf_calib_for_device picks it by card name.
set(IMD_PERF_CALIB_H100 "${PROJECT_SOURCE_DIR}/src/host/calib/h100_sm90.calib")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${IMD_PERF_CALIB_H100}")
file(READ "${IMD_PERF_CALIB_H100}" IMD_PERF_CALIB_TEXT)
set(IMD_CALIB_FILE "${IMD_PERF_CALIB_H100}")
include("${PROJECT_SOURCE_DIR}/src/host/calib/check_strings.cmake")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated_perf/perf_calib_h100.inc"
     CONTENT "// Generated by CMake from src/host/calib/h100_sm90.calib (DESIGN §6c.11).\nconstexpr char kPerfCalibH100[] = R\"IMDCALIB(@IMD_PERF_CALIB_TEXT@)IMDCALIB\";\n"
     @ONLY)
# DESIGN §6c.11: the RTX PRO 6000 Blackwell table, the same way; imd_perf_calib_for_device returns it for compute capability 12.0.
set(IMD_PERF_CALIB_RTXPRO6000 "${PROJECT_SOURCE_DIR}/src/host/calib/rtxpro6000_sm120.calib")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${IMD_PERF_CALIB_RTXPRO6000}")
file(READ "${IMD_PERF_CALIB_RTXPRO6000}" IMD_PERF_CALIB_TEXT)
set(IMD_CALIB_FILE "${IMD_PERF_CALIB_RTXPRO6000}")
include("${PROJECT_SOURCE_DIR}/src/host/calib/check_strings.cmake")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated_perf/perf_calib_rtxpro6000.inc"
     CONTENT "// Generated by CMake from src/host/calib/rtxpro6000_sm120.calib (DESIGN §6c.11).\nconstexpr char kPerfCalibRtxPro6000[] = R\"IMDCALIB(@IMD_PERF_CALIB_TEXT@)IMDCALIB\";\n"
     @ONLY)
# Issue 109 (host API 29): the predicted B200 table (derived, not measured; DESIGN §6c.11), the same way.
set(IMD_PERF_CALIB_B200 "${PROJECT_SOURCE_DIR}/src/host/calib/b200_sm100_predicted.calib")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${IMD_PERF_CALIB_B200}")
file(READ "${IMD_PERF_CALIB_B200}" IMD_PERF_CALIB_TEXT)
set(IMD_CALIB_FILE "${IMD_PERF_CALIB_B200}")
include("${PROJECT_SOURCE_DIR}/src/host/calib/check_strings.cmake")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated_perf/perf_calib_b200.inc"
     CONTENT "// Generated by CMake from src/host/calib/b200_sm100_predicted.calib (DESIGN §6c.11).\nconstexpr char kPerfCalibB200[] = R\"IMDCALIB(@IMD_PERF_CALIB_TEXT@)IMDCALIB\";\n"
     @ONLY)
target_include_directories(immerdink_host PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated_perf")
target_link_libraries(immerdink_host PRIVATE imd_constants imd_warnings)
set_target_properties(immerdink_host PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
                                                CXX_EXTENSIONS OFF
                                                CXX_VISIBILITY_PRESET hidden
                                                VISIBILITY_INLINES_HIDDEN ON)
# Internal headers (src/, src/host/) for libimmerdink and the unit tests.
add_library(imd_host_internal INTERFACE)
target_include_directories(imd_host_internal INTERFACE
  "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/src/host")
target_link_libraries(imd_host_internal INTERFACE immerdink_host imd_constants)
# DESIGN §6e: the C floor of the planner queries (ns per host-library call in a C loop),
# driven by bench/planner_overhead.py. CPU only; built in host-only builds too.
add_executable(imd_planner_floor bench/planner_floor.c)
target_link_libraries(imd_planner_floor PRIVATE immerdink_host imd_warnings)

if(NOT IMMERDINK_HOST_ONLY)
# --- CUTLASS (header-only, CUDA translation units only) ----------------------------------
if(NOT EXISTS "${IMMERDINK_CUTLASS_DIR}/include/cutlass/cutlass.h")
  message(FATAL_ERROR
    "CUTLASS not found at ${IMMERDINK_CUTLASS_DIR}. Run\n"
    "  git submodule update --init --depth 1 third_party/cutlass\n"
    "or configure with -DIMMERDINK_CUTLASS_DIR=/path/to/cutlass (v4.8.0).")
endif()
add_library(imd_cutlass INTERFACE)
target_include_directories(imd_cutlass SYSTEM INTERFACE "${IMMERDINK_CUTLASS_DIR}/include")
target_compile_options(imd_cutlass INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -diag-suppress=20012>)

# --- Hopper K4 (optional component, issue 22) ---------------------------------------------
# AUTO: on when nvcc >= 12.0 (sm_90a), CUTLASS is 3.x or later and CMAKE_CUDA_ARCHITECTURES names 90 / 90a (any suffix) or all / all-major. Off
# otherwise (NOT for "native": the detected GPU is not known at configure time), and then the library is built exactly as before (nothing below is
# evaluated, gemm_k4.cu compiles without IMD_K4_WGMMA). A build meant for a Hopper configures with -DIMMERDINK_K4_WGMMA=ON (the cluster does),
# so an AUTO that came out OFF cannot go unnoticed: tests/test_k4_wgmma.py fails on a cc 9.0 device whose library has no backend.
set(IMD_K4_WGMMA_ENABLED OFF)
if(NOT IMMERDINK_K4_WGMMA STREQUAL "OFF")
  set(_imd_cutlass_major 0)
  file(STRINGS "${IMMERDINK_CUTLASS_DIR}/include/cutlass/version.h" _imd_cutlass_ver REGEX "define CUTLASS_MAJOR")
  if(_imd_cutlass_ver MATCHES "CUTLASS_MAJOR ([0-9]+)")
    set(_imd_cutlass_major "${CMAKE_MATCH_1}")
  endif()
  set(_imd_has90 OFF)
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_a MATCHES "^90" OR _a MATCHES "^all")
      set(_imd_has90 ON)
    endif()
  endforeach()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0 OR _imd_cutlass_major LESS 3)
    if(IMMERDINK_K4_WGMMA STREQUAL "ON")
      message(FATAL_ERROR "IMMERDINK_K4_WGMMA=ON needs nvcc >= 12.0 (have ${CMAKE_CUDA_COMPILER_VERSION}) and CUTLASS >= 3 (have major ${_imd_cutlass_major})")
    endif()
  elseif(IMMERDINK_K4_WGMMA STREQUAL "ON" OR _imd_has90)
    set(IMD_K4_WGMMA_ENABLED ON)
  endif()
endif()
message(STATUS "Hopper wgmma K4 backend: ${IMD_K4_WGMMA_ENABLED} (IMMERDINK_K4_WGMMA=${IMMERDINK_K4_WGMMA}, architectures ${CMAKE_CUDA_ARCHITECTURES})")

# --- B200 K4 (optional component, issue 109 Step 5) -----------------------------------------
# ON or OFF, never AUTO: the backend has no B200 measurement behind it yet, so a build carries it only when asked to (the local
# all-architecture check build and a B200 run kit do). tcgen05 exists in sm_100a code only: the kernels are compiled for 100a-real
# in an object library of their own, whatever architectures the rest is built for; 100a SASS runs on compute capability 10.0
# alone (not 10.3, not 11.x / 12.x), and gemm_k4.cu reaches it only on a 10.0 device whose loaded image reports binaryVersion 100.
if(IMMERDINK_K4_TCGEN05)
  set(_imd_cutlass_mm "0.0")
  file(STRINGS "${IMMERDINK_CUTLASS_DIR}/include/cutlass/version.h" _imd_cutlass_v REGEX "define CUTLASS_(MAJOR|MINOR) ")
  if(_imd_cutlass_v MATCHES "CUTLASS_MAJOR ([0-9]+).*CUTLASS_MINOR ([0-9]+)")
    set(_imd_cutlass_mm "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8 OR _imd_cutlass_mm VERSION_LESS 4.8)
    message(FATAL_ERROR "IMMERDINK_K4_TCGEN05=ON needs nvcc >= 12.8 (have ${CMAKE_CUDA_COMPILER_VERSION}) and CUTLASS >= 4.8 (have ${_imd_cutlass_mm})")
  endif()
endif()
message(STATUS "B200 tcgen05 K4 backend: ${IMMERDINK_K4_TCGEN05}")

# --- Library -----------------------------------------------------------------------------
# The library: C ABI (api.cpp), K0-K5 + DIRECT kernels (contract.cu), K4 CUTLASS GEMM
# (gemm_k4.cu, one K4Gemm instantiation per configuration in src/k4/).
# Test-only hooks (src/test_hooks.cpp: launch-limit override, lowering dump) are built only
# with IMMERDINK_BUILD_TESTS=ON, and the benchmark phase marks (src/profile.cpp) only with
# IMMERDINK_PROFILE=ON; a production build exports neither.
# v1.21 (§6i): the hardware GEMM mode's dispatcher (hwgemm.cu) and its CUTLASS FP64 kernels,
# one file per architecture family (src/hwgemm/).
add_library(immerdink SHARED src/api.cpp src/device_state.cpp src/contract.cu src/gemm_k4.cu
  src/k4/k4_cfg0.cu src/k4/k4_cfg1.cu src/k4/k4_cfg2.cu src/k4/k4_cfg3.cu
  src/hwgemm.cu src/hwgemm/hw_sm80.cu src/hwgemm/hw_sm90.cu
  src/hwgemm/hw_own_sm80.cu src/hwgemm/hw_own_sm90.cu src/permute.cu)
if(IMD_K4_WGMMA_ENABLED)
  # The wgmma instructions exist in sm_90a code only (not in "90"): the kernels are compiled for 90a-real in an object library of
  # their own and linked into libimmerdink, whatever architectures the rest is built for. On any other device the image is simply
  # never selected (gemm_k4.cu launches nothing of it there; a library with a 90a-only object runs on sm_89 also with
  # CUDA_MODULE_LOADING=EAGER, checked 2026-10-26). NDEBUG always: a CUTLASS assert left in the main loop makes ptxas serialise the wgmma (C7510).
  add_library(imd_k4_hopper OBJECT src/k4/hopper/k4_wgmma_v0.cu)
  set_target_properties(imd_k4_hopper PROPERTIES CUDA_ARCHITECTURES "90a-real" CUDA_VISIBILITY_PRESET hidden
                                                 VISIBILITY_INLINES_HIDDEN ON POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(imd_k4_hopper PRIVATE NDEBUG)
  target_link_libraries(imd_k4_hopper PRIVATE imd_host_internal imd_cutlass imd_warnings)
  target_sources(immerdink PRIVATE $<TARGET_OBJECTS:imd_k4_hopper>)
  target_compile_definitions(immerdink PRIVATE IMD_K4_WGMMA=1)
endif()
if(IMMERDINK_K4_TCGEN05)
  # The same arrangement as imd_k4_hopper, for sm_100a (src/k4/sm100/, host/k4_tc05.hpp). NDEBUG always, as there.
  add_library(imd_k4_sm100 OBJECT src/k4/sm100/k4_tc05_v0.cu)
  set_target_properties(imd_k4_sm100 PROPERTIES CUDA_ARCHITECTURES "100a-real" CUDA_VISIBILITY_PRESET hidden
                                                VISIBILITY_INLINES_HIDDEN ON POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(imd_k4_sm100 PRIVATE NDEBUG)
  target_link_libraries(imd_k4_sm100 PRIVATE imd_host_internal imd_cutlass imd_warnings)
  target_sources(immerdink PRIVATE $<TARGET_OBJECTS:imd_k4_sm100>)
  target_compile_definitions(immerdink PRIVATE IMD_K4_TCGEN05=1)
endif()
if(IMMERDINK_BUILD_TESTS)
  target_sources(immerdink PRIVATE src/test_hooks.cpp)
  # contract.cu's test-only kernels and counters (imd_test_crt_elem, imd_test_k5_launch_counts)
  target_compile_definitions(immerdink PRIVATE IMD_BUILD_TEST_HOOKS=1)
endif()
if(NOT IMMERDINK_SEQ_TWINS)
  target_compile_definitions(immerdink PRIVATE IMD_NO_SEQ_TWINS=1)
endif()
if(NOT IMMERDINK_KL_TIMERS STREQUAL "0")
  target_compile_definitions(immerdink PRIVATE IMD_KL_TIMERS=${IMMERDINK_KL_TIMERS})
endif()
if(IMMERDINK_SM75_TEST_BUILD)
  target_compile_definitions(immerdink PRIVATE IMD_ARCH_FLOOR=75)  # src/k4/k4_ops.hpp
endif()
if(IMMERDINK_PROFILE)
  target_sources(immerdink PRIVATE src/profile.cpp)
  target_compile_definitions(immerdink PRIVATE IMMERDINK_PROFILE=1)
endif()
target_include_directories(immerdink PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
# PUBLIC immerdink_host: the CUDA-free half of the ABI (imd_workspace_size, imd_status_string,
# the host queries) lives there; libimmerdink has it as a DT_NEEDED dependency.
target_link_libraries(immerdink PUBLIC immerdink_host CUDA::cudart
                                PRIVATE imd_host_internal imd_cutlass imd_warnings)
set_target_properties(immerdink PROPERTIES CXX_VISIBILITY_PRESET hidden
                                           CUDA_VISIBILITY_PRESET hidden
                                           VISIBILITY_INLINES_HIDDEN ON)

endif()  # NOT IMMERDINK_HOST_ONLY

# --- Tests -------------------------------------------------------------------------------
if(IMMERDINK_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
