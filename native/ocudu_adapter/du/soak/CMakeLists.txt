# Workshop step I-04 (du_soak), a pass of Sprint 5.3: the observer pool of a scheduled DU, with
# the ring and the timed path.
#
# This directory builds in two ways.
#   1. From native/ocudu_adapter/du/CMakeLists.txt, inside an adapter build: the host-free pool
#      and its unit target. In the build that scripts/native_du.py configures with the gNB
#      import and the route to the receiver's estimate, du_gnb also compiles ring_handoff.cpp,
#      the device side of the pool.
#   2. On its own, with a C++17 compiler and no OCUDU source, no OCUDU build and no CUDA: the
#      pool with the cores it reads, compiled from their sources. tests/unit/test_du_soak.py
#      builds it that way.
# The standalone build of native/ocudu_adapter/du does not include this directory: its cases are
# those of Sprint 5.1, as that sprint was accepted.
cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(du_soak LANGUAGES CXX)
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Build the observer pool out of tree.")
  endif()
  enable_testing()
endif()

set(DU_SOAK_ADAPTER "${CMAKE_CURRENT_SOURCE_DIR}/../..")
find_package(Threads REQUIRED)
# Inside an adapter build the cores are targets already. On its own this directory compiles the
# same sources with the same flags. The capture core brings the ring, the glue and the two cores
# it reads.
if(NOT TARGET estimate_core)
  add_subdirectory("${DU_SOAK_ADAPTER}/estimate" estimate)
endif()
if(NOT TARGET grant_core)
  add_library(grant_core STATIC "${DU_SOAK_ADAPTER}/du/grant_core.cpp")
  target_include_directories(grant_core PUBLIC "${DU_SOAK_ADAPTER}/du")
  target_link_libraries(grant_core PUBLIC replay_core Threads::Threads)
  set_target_properties(grant_core PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_compile_options(grant_core PRIVATE -O2 -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)
endif()

# The pool moves bytes, sets validity bits and keeps the account. The device is behind the
# interface credit_copier: ring_handoff.cpp implements it with the CUDA runtime, and the unit
# target with a fake.
add_library(obs_pool STATIC obs_pool.cpp)
target_include_directories(obs_pool PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(obs_pool PUBLIC estimate_core obs_publisher obs_ring Threads::Threads)
set_target_properties(obs_pool PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(obs_pool PRIVATE -O2 -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)

# Unit target: the pool, the ledger of the DU, the ring and a fake device. One CTest case per
# unit case. It reads the time rules of the sensing core from that core's own header, so that a
# record of the pool has the sample times the sensor requires.
add_executable(obs_pool_test tests/obs_pool_test.cpp "${DU_SOAK_ADAPTER}/transport/tests/alloc_count.cpp")
target_include_directories(obs_pool_test PRIVATE "${DU_SOAK_ADAPTER}/../sense_core/src")
target_link_libraries(obs_pool_test PRIVATE obs_pool grant_core)
set_target_properties(obs_pool_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_options(obs_pool_test PRIVATE -O1 -Wall -Wextra -Wshadow)
set(OBS_POOL_CASES two_credits old_epoch block_offset back_to_back reconcile no_allocation threads refusals)
foreach(case IN LISTS OBS_POOL_CASES)
  add_test(NAME obs_pool_${case} COMMAND obs_pool_test ${case})
endforeach()
