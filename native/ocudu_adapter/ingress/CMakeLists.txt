# Sprint 5.4 (split_profiles), built with Sprint 5.1: ingress of stored receiver grids into a DU.
#
# This directory builds in two ways.
#   1. From native/ocudu_adapter/CMakeLists.txt, through scripts/native_adapter.py and
#      scripts/native_du.py: the host-free ingress core and its unit target. The adapter at the
#      upper-PHY grid, upper_phy_grid.cpp, is compiled into du_gnb by du/CMakeLists.txt.
#   2. On its own, with a C++17 compiler and no OCUDU source or build: the same, with the cores
#      of replay/ and du/ compiled from their sources. tests/unit/test_du_grants.py builds it
#      that way, through du/.
cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(ingress_core LANGUAGES CXX)
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Build the ingress core out of tree.")
  endif()
  enable_testing()
endif()

# Inside the adapter build the cores are targets already. On its own this directory compiles the
# same sources with the same flags.
find_package(Threads REQUIRED)
if(NOT TARGET replay_core)
  add_library(replay_core STATIC "${CMAKE_CURRENT_SOURCE_DIR}/../replay/replay_core.cpp")
  target_include_directories(replay_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../replay")
  set_target_properties(replay_core PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_compile_options(replay_core PRIVATE
    -O2 -ffp-contract=off -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)
endif()
if(NOT TARGET grant_core)
  add_library(grant_core STATIC "${CMAKE_CURRENT_SOURCE_DIR}/../du/grant_core.cpp")
  target_include_directories(grant_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/../du")
  target_link_libraries(grant_core PUBLIC replay_core Threads::Threads)
  set_target_properties(grant_core PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_compile_options(grant_core PRIVATE -O2 -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)
endif()

# The ingress core includes the grant binding core and the channel application core and nothing
# of OCUDU. It computes nothing: it binds files by their hash and hands out rows.
add_library(ingress_core STATIC ingress_core.cpp)
target_include_directories(ingress_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ingress_core PUBLIC grant_core replay_core Threads::Threads)
set_target_properties(ingress_core PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(ingress_core PRIVATE -O2 -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)

# Unit target: the three cores, doubles and the counting allocator of the ring's producer glue.
# One CTest case per unit case.
add_executable(ingress_core_test tests/ingress_core_test.cpp
  "${CMAKE_CURRENT_SOURCE_DIR}/../transport/tests/alloc_count.cpp")
target_link_libraries(ingress_core_test PRIVATE ingress_core)
set_target_properties(ingress_core_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_options(ingress_core_test PRIVATE -O1 -Wall -Wextra -Wshadow)
set(INGRESS_CORE_CASES store rows two_grants feed two_sectors)
foreach(case IN LISTS INGRESS_CORE_CASES)
  add_test(NAME ingress_core_${case} COMMAND ingress_core_test ${case})
endforeach()
