# DESIGN §6h.7: which architectures K4 may be compiled for. Its one multiply is the INT8 m16n8k32 instruction, which needs
# sm_80; CUTLASS compiles it to nothing below in a release build, and the results would be wrong. The top-level CMakeLists.txt
# includes this; ctest k4_archs_* runs it as a script:
#   cmake -DCMAKE_CUDA_ARCHITECTURES=<list> [-DIMMERDINK_SM75_TEST_BUILD=ON] -P src/k4/check_archs.cmake
# Lists without numbers ("native", "all") are checked by the compiler: src/k4/k4_cfg.cuh stops on the same condition.
if(IMMERDINK_SM75_TEST_BUILD)
  if(NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "75-real")
    message(FATAL_ERROR "IMMERDINK_SM75_TEST_BUILD=ON builds for 75-real alone (have ${CMAKE_CUDA_ARCHITECTURES}): "
                        "add -DCMAKE_CUDA_ARCHITECTURES=75-real")
  endif()
else()
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_a MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS 80)
      message(FATAL_ERROR "CUDA architecture ${_a}: K4's INT8 multiply needs sm_80. For the sm_75 test library (DESIGN "
                          "6h.7) configure with -DIMMERDINK_SM75_TEST_BUILD=ON -DCMAKE_CUDA_ARCHITECTURES=75-real")
    endif()
  endforeach()
endif()
