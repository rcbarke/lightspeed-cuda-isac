# Workshop step I-07 (channel_sources): SRS as a sensing source, staged on the estimator of the pin.
#
# This directory builds in two ways.
#   1. From native/ocudu_adapter/CMakeLists.txt, through scripts/native_adapter.py: the host-free
#      SRS core, its unit target and srs_stage, which links the core, the channel application
#      core of replay/ and the accepted OCUDU build.
#   2. On its own, with a C++17 compiler and no OCUDU source or build: the SRS core and its unit
#      target. tests/unit/test_channel_sources.py builds it that way.
# No tool of the demonstration links anything of this directory.
cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(srs_core LANGUAGES CXX)
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Build the SRS core out of tree.")
  endif()
  enable_testing()
endif()

# The channel application core of Sprint 2.3 owns the grids and the hash. Inside the adapter build
# it is the target of replay/. On its own this directory compiles the same source with the same flags.
if(NOT TARGET replay_core)
  add_library(replay_core STATIC "${CMAKE_CURRENT_SOURCE_DIR}/../replay/replay_core.cpp")
  target_include_directories(replay_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../replay")
  set_target_properties(replay_core PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_compile_options(replay_core PRIVATE
    -O2 -ffp-contract=off -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)
endif()

# The SRS core includes the channel application core and nothing of OCUDU. The arithmetic of its
# least squares is fixed by the source: no contraction and no value-changing optimization.
add_library(srs_core STATIC srs_core.cpp)
target_include_directories(srs_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(srs_core PUBLIC replay_core)
set_target_properties(srs_core PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(srs_core PRIVATE
  -O2 -ffp-contract=off -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)

# Unit target: the two cores and doubles only. One CTest case per unit case.
add_executable(srs_core_test tests/srs_core_test.cpp)
target_link_libraries(srs_core_test PRIVATE srs_core)
set_target_properties(srs_core_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_options(srs_core_test PRIVATE -O1 -ffp-contract=off -Wall -Wextra -Wshadow)
set(SRS_CORE_CASES default_entries table mask ports refusals least_squares unity denormalized summary)
foreach(case IN LISTS SRS_CORE_CASES)
  add_test(NAME srs_core_${case} COMMAND srs_core_test ${case})
endforeach()

# The tool needs the pinned grid, the pinned sequence generator and the pinned SRS estimator, so
# it exists only in the adapter build.
if(TARGET ocudu_pin_fixture)
  # Compiled like grid_apply and replay_pusch, with the flags of the pinned test and no other. It
  # computes no estimate itself: the least squares is in the core, with the flags of the core.
  add_executable(srs_stage srs_stage.cpp)
  target_link_libraries(srs_stage PRIVATE srs_core replay_core ocudu_pin_fixture)

  add_test(NAME srs_stage_help COMMAND srs_stage --help)
  set_tests_properties(srs_stage_help PROPERTIES PASS_REGULAR_EXPRESSION "--plan FILE --output-dir DIR")
  add_test(NAME srs_stage_refuses_missing_arguments COMMAND srs_stage --fixture)
  set_tests_properties(srs_stage_refuses_missing_arguments PROPERTIES WILL_FAIL TRUE)
  # The unit vectors of the card through the pinned grid, the pinned generator and the pinned host
  # estimator. It requests no CUDA estimator, so the adapter build starts no work on a device.
  add_test(NAME srs_stage_host_unity COMMAND srs_stage --self-test)
  set_tests_properties(srs_stage_host_unity PROPERTIES
    PASS_REGULAR_EXPRESSION "srs_stage self-test: all checks passed" FAIL_REGULAR_EXPRESSION "FAIL  ")
endif()
