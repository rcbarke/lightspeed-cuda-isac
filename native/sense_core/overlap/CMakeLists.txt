# Workshop step I-05 (memory_paths), a pass of Sprint 5.5: the sensor process of the study of GPU
# sharing, with the two factors that force a sensor to overlap a receiver on one device.
#
# This directory builds in two ways.
#   1. From native/sense_core/CMakeLists.txt, inside a build of the sensing core: the host-free
#      core overlap_core with its unit target, and sense_overlap, which binds that core to a plan
#      of the sensing core and to the observation ring. scripts/native_core.py builds it that way
#      and runs its cases with those of the core.
#   2. On its own, with a C++17 compiler and nothing else: no CUDA, no TensorRT, no artifact and
#      no library of the core. The host-free core and its unit target, compiled against the
#      headers of the core. tests/unit/test_memory_paths.py builds it that way.
# Nothing of the demonstration links this directory: sense_host, sense_feed and the library of the
# core are built from the files they were built from before.
cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(sense_overlap LANGUAGES CXX)
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Build the overlap core out of tree.")
  endif()
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
  enable_testing()
endif()

set(OVERLAP_SENSE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(OVERLAP_RING_ROOT "${OVERLAP_SENSE_ROOT}/../obs_ring")
set(OVERLAP_WARNINGS -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)

# The factors and the loop. It reads plain structures of the core's public header, the record
# definition of the ring and the time rules of the core, and links none of them.
add_library(overlap_core STATIC overlap_core.cpp)
target_include_directories(overlap_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}" "${OVERLAP_SENSE_ROOT}/include" "${OVERLAP_SENSE_ROOT}/src" "${OVERLAP_SENSE_ROOT}/host"
  "${OVERLAP_RING_ROOT}/include")
set_target_properties(overlap_core PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(overlap_core PRIVATE -O2 -ffp-contract=off ${OVERLAP_WARNINGS})

# Unit target: the loop on a double of the plan that keeps the window rules of the core. One CTest
# case per unit case.
add_executable(overlap_core_test tests/overlap_core_test.cpp "${OVERLAP_SENSE_ROOT}/tests/alloc_count.cpp")
target_link_libraries(overlap_core_test PRIVATE overlap_core)
set_target_properties(overlap_core_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_options(overlap_core_test PRIVATE -O1 -ffp-contract=off -Wall -Wextra -Wshadow)
set(OVERLAP_CORE_CASES phase_slots phase_times one_per_window load_repeats labels backlog stale bounded refusals)
foreach(case IN LISTS OVERLAP_CORE_CASES)
  add_test(NAME overlap_core_${case} COMMAND overlap_core_test ${case})
  set_tests_properties(overlap_core_${case} PROPERTIES TIMEOUT 120)
endforeach()

# The sensor process, only inside a build of the sensing core. It lies beside sense_host in the
# build directory. In a build with the CUDA device it asks the runtime what its own context sees
# of the device.
if(TARGET sense_core)
  add_executable(sense_overlap sense_overlap.cpp)
  target_include_directories(sense_overlap PRIVATE "${OVERLAP_SENSE_ROOT}/host" "${OVERLAP_SENSE_ROOT}/src")
  target_link_libraries(sense_overlap PRIVATE overlap_core sense_core obs_ring)
  set_target_properties(sense_overlap PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  target_compile_options(sense_overlap PRIVATE -O2 -ffp-contract=off ${OVERLAP_WARNINGS})
  if(NOT SENSE_CORE_HOST_ONLY)
    target_compile_definitions(sense_overlap PRIVATE SENSE_OVERLAP_CUDA)
  endif()
  add_test(NAME sense_overlap_help COMMAND sense_overlap --help)
  set_tests_properties(sense_overlap_help PROPERTIES PASS_REGULAR_EXPRESSION "--window-phase NAME")
  add_test(NAME sense_overlap_study COMMAND sense_overlap --study)
  set_tests_properties(sense_overlap_study PROPERTIES PASS_REGULAR_EXPRESSION "sense-overlap-submission/v1")
endif()
