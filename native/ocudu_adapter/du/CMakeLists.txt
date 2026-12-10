# Sprint 5.1 (du_grants): binding of live uplink allocations to received grids on the DU of the pin.
#
# This directory builds in three ways.
#   1. From native/ocudu_adapter/CMakeLists.txt, through scripts/native_adapter.py: the host-free
#      cores and their unit targets. No tool of the demonstration links them, and the adapter
#      tools of the demonstration are compiled as before.
#   2. The same with the gNB import, through scripts/native_du.py: besides the cores, du_gnb,
#      the gNB of the pinned source with the O-DU application unit of this directory in place of
#      the library of the dynamic split. It exists only in that build.
#   3. On its own, with a C++17 compiler and no OCUDU source or build: the cores of this
#      directory, of ingress/ and of replay/ and their unit targets. tests/unit/test_du_grants.py
#      builds it that way.
cmake_minimum_required(VERSION 3.18)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(grant_core LANGUAGES CXX)
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "Build the grant binding core out of tree.")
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

# The grant binding core includes the channel application core, for the hash and the error
# types, and nothing of OCUDU. ingress/ defines the same target when it is configured first.
if(NOT TARGET grant_core)
  add_library(grant_core STATIC grant_core.cpp)
  target_include_directories(grant_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(grant_core PUBLIC replay_core Threads::Threads)
  set_target_properties(grant_core PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
  target_compile_options(grant_core PRIVATE -O2 -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)
endif()
if(NOT TARGET ingress_core)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ingress" ingress)
endif()

# The session of one run of a DU: the plan, the declared set, the stimulus store, the ledger and
# the records. Host-free.
add_library(du_session STATIC du_session.cpp)
target_include_directories(du_session PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(du_session PUBLIC ingress_core grant_core replay_core Threads::Threads)
set_target_properties(du_session PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_options(du_session PRIVATE -O2 -Wall -Wextra -Wshadow -Wnon-virtual-dtor -Wsuggest-override)

# Workshop step I-04, a pass of Sprint 5.3: the observer pool of a scheduled DU, host-free, with
# its unit target. It reads the capture core of Sprint 5.2, so it exists in every adapter build
# and not in the build of this directory on its own, whose cases are those of Sprint 5.1.
if(TARGET estimate_core AND NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_subdirectory(soak)
endif()

# Unit targets: the cores, doubles and the counting allocator of the ring's producer glue.
# One CTest case per unit case.
add_executable(grant_core_test tests/grant_core_test.cpp
  "${CMAKE_CURRENT_SOURCE_DIR}/../transport/tests/alloc_count.cpp")
target_link_libraries(grant_core_test PRIVATE grant_core)
set_target_properties(grant_core_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_options(grant_core_test PRIVATE -O1 -Wall -Wextra -Wshadow)
set(GRANT_CORE_CASES sfn_wrap wrap_keys two_ues out_of_order canceled reused_generation restart declared_set reasons
    late_and_missing stimulus_order accounting refusals threads)
foreach(case IN LISTS GRANT_CORE_CASES)
  add_test(NAME grant_core_${case} COMMAND grant_core_test ${case})
endforeach()

add_executable(du_session_test tests/du_session_test.cpp
  "${CMAKE_CURRENT_SOURCE_DIR}/../transport/tests/alloc_count.cpp")
target_link_libraries(du_session_test PRIVATE du_session)
set_target_properties(du_session_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_compile_options(du_session_test PRIVATE -O1 -Wall -Wextra -Wshadow)
set(DU_SESSION_CASES refusals run stopped_early)
foreach(case IN LISTS DU_SESSION_CASES)
  add_test(NAME du_session_${case} COMMAND du_session_test ${case})
endforeach()

# The DU itself needs the gNB of the pinned source, so it exists only in the adapter build that
# scripts/native_du.py configures: that script reads the compile flags and the link line of the
# target gnb from the build of the patched receiver, finds the two functions that the grant
# binding enters at in its archives, and writes all of it to the file OCUDU_GNB_IMPORT names.
# An import of an earlier build names another function for the receiver's side and is refused.
if(TARGET ocudu_pin_fixture AND OCUDU_GNB_IMPORT)
  if(NOT EXISTS "${OCUDU_GNB_IMPORT}")
    message(FATAL_ERROR "OCUDU_GNB_IMPORT does not name an import file. Run: python scripts/native_du.py build")
  endif()
  include("${OCUDU_GNB_IMPORT}")
  foreach(name IN ITEMS OCUDU_GNB_SOURCE OCUDU_GNB_SYMBOL_MAKE_DU_HIGH OCUDU_GNB_SYMBOL_MAKE_DU_LOW)
    if(NOT ${name})
      message(FATAL_ERROR "The gNB import does not set ${name}. Run: python scripts/native_du.py build")
    endif()
  endforeach()
  if(NOT EXISTS "${OCUDU_GNB_SOURCE}")
    message(FATAL_ERROR "The gNB import names the source ${OCUDU_GNB_SOURCE}, which does not exist.")
  endif()

  # Everything the target gnb of the pinned build compiles and links with, but for the library
  # that defines its O-DU application unit: the archive stays on the link line, and its member
  # with that definition is never pulled, because replay_unit.cpp defines the function first.
  add_library(ocudu_gnb_app INTERFACE)
  target_compile_options(ocudu_gnb_app INTERFACE ${OCUDU_GNB_CXX_FLAGS})
  if(OCUDU_GNB_CXX_DEFINES)
    target_compile_definitions(ocudu_gnb_app INTERFACE ${OCUDU_GNB_CXX_DEFINES})
  endif()
  if(OCUDU_GNB_SYSTEM_INCLUDES)
    target_include_directories(ocudu_gnb_app SYSTEM INTERFACE ${OCUDU_GNB_SYSTEM_INCLUDES})
  endif()
  if(OCUDU_GNB_LINK_OPTIONS)
    target_link_options(ocudu_gnb_app INTERFACE ${OCUDU_GNB_LINK_OPTIONS})
  endif()
  target_link_libraries(ocudu_gnb_app INTERFACE
    -Wl,--start-group ${OCUDU_GNB_ARCHIVES} -Wl,--end-group ${OCUDU_GNB_LINK_ITEMS})

  # The scheduler's side, part 1 of the binding, is compiled with the PHY headers removed from
  # its include path: every include directory of the pinned source that holds ocudu/phy is
  # replaced by a directory of links to everything beside it. The objects of that compilation
  # are the ones du_gnb links, so the executable cannot hold a scheduler's side that reads a
  # header of a PHY.
  set(DU_NO_PHY_INCLUDES "")
  set(DU_NO_PHY_MIRRORS "")
  set(mirror_index 0)
  foreach(directory IN LISTS OCUDU_GNB_INCLUDES)
    if(IS_DIRECTORY "${directory}/ocudu/phy")
      set(mirror "${CMAKE_CURRENT_BINARY_DIR}/no_phy_include_${mirror_index}")
      math(EXPR mirror_index "${mirror_index} + 1")
      file(REMOVE_RECURSE "${mirror}")
      file(MAKE_DIRECTORY "${mirror}/ocudu")
      file(GLOB entries RELATIVE "${directory}/ocudu" "${directory}/ocudu/*")
      foreach(entry IN LISTS entries)
        if(NOT entry STREQUAL "phy")
          file(CREATE_LINK "${directory}/ocudu/${entry}" "${mirror}/ocudu/${entry}" SYMBOLIC)
        endif()
      endforeach()
      file(GLOB others RELATIVE "${directory}" "${directory}/*")
      foreach(entry IN LISTS others)
        if(NOT entry STREQUAL "ocudu")
          file(CREATE_LINK "${directory}/${entry}" "${mirror}/${entry}" SYMBOLIC)
        endif()
      endforeach()
      list(APPEND DU_NO_PHY_INCLUDES "${mirror}")
      list(APPEND DU_NO_PHY_MIRRORS "${mirror}")
    elseif(NOT EXISTS "${directory}/include/ocudu/phy")
      # A directory that holds the whole source tree would give a second route to the headers of
      # the PHY, as include/ocudu/phy/...: the scheduler's side includes nothing through it.
      list(APPEND DU_NO_PHY_INCLUDES "${directory}")
    endif()
  endforeach()
  if(NOT DU_NO_PHY_MIRRORS)
    message(FATAL_ERROR "No include directory of the gNB import holds ocudu/phy: the build cannot show that the "
                        "scheduler's side compiles without the headers of the PHY.")
  endif()
  add_library(du_scheduler_side OBJECT sched_binding.cpp du_high_wrap.cpp du_runtime.cpp)
  target_compile_options(du_scheduler_side PRIVATE ${OCUDU_GNB_CXX_FLAGS})
  if(OCUDU_GNB_CXX_DEFINES)
    target_compile_definitions(du_scheduler_side PRIVATE ${OCUDU_GNB_CXX_DEFINES})
  endif()
  target_compile_definitions(du_scheduler_side PRIVATE ISAC_SYMBOL_MAKE_DU_HIGH=${OCUDU_GNB_SYMBOL_MAKE_DU_HIGH})
  target_include_directories(du_scheduler_side PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../ingress" "${CMAKE_CURRENT_SOURCE_DIR}/../replay"
    ${DU_NO_PHY_INCLUDES})
  if(OCUDU_GNB_SYSTEM_INCLUDES)
    target_include_directories(du_scheduler_side SYSTEM PRIVATE ${OCUDU_GNB_SYSTEM_INCLUDES})
  endif()

  # The scheduler of the pinned source, corrected in one function. Where the configuration of a
  # UE is confirmed before the HARQ-ACK of its contention resolution arrives, the pinned source
  # takes the UE out of fallback mode without adding it to a slice, and no scheduler serves it
  # again. The test mode of the DU-high produces that order whenever the ConRes CE and the SDU
  # of the RRC setup share a PDSCH, so a launch without the correction serves its test UE or
  # does not, by the slot in which the UE was created (pin/). scripts/native_du.py applies the
  # hunk to a copy of the one source in the build directory, and names the copy, the directory
  # the source was read from and the compile recipe of its own target in the import. The object
  # of the copy is linked into du_gnb as an object: it defines everything the member of the
  # scheduler's archive defines, so that member is never pulled, and a link that pulled it
  # would stop on a second definition. Nothing of the pinned source or of a receiver build is
  # written to. sched_attach_hook.h is read by that one translation unit and by no other.
  foreach(name IN ITEMS OCUDU_SCHED_SOURCE OCUDU_SCHED_ORIGIN_DIR OCUDU_SCHED_ARCHIVE OCUDU_SCHED_MEMBER)
    if(NOT ${name})
      message(FATAL_ERROR "The gNB import does not set ${name}: it was written before the DU held the correction "
                          "of the scheduler. Run: python scripts/native_du.py build")
    endif()
  endforeach()
  if(NOT EXISTS "${OCUDU_SCHED_SOURCE}")
    message(FATAL_ERROR "The gNB import names the corrected source ${OCUDU_SCHED_SOURCE}, which does not exist. "
                        "Run: python scripts/native_du.py build")
  endif()
  add_library(du_scheduler_attach OBJECT "${OCUDU_SCHED_SOURCE}")
  target_compile_options(du_scheduler_attach PRIVATE ${OCUDU_SCHED_CXX_FLAGS}
    "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/sched_attach_hook.h\"")
  if(OCUDU_SCHED_CXX_DEFINES)
    target_compile_definitions(du_scheduler_attach PRIVATE ${OCUDU_SCHED_CXX_DEFINES})
  endif()
  # The copy lies in the build directory. The headers that the source names beside itself are
  # those of the directory it was copied from.
  target_include_directories(du_scheduler_attach PRIVATE "${OCUDU_SCHED_ORIGIN_DIR}" ${OCUDU_SCHED_INCLUDES})
  if(OCUDU_SCHED_SYSTEM_INCLUDES)
    target_include_directories(du_scheduler_attach SYSTEM PRIVATE ${OCUDU_SCHED_SYSTEM_INCLUDES})
  endif()

  # du_gnb: gnb.cpp of the pinned source, as it is, with the O-DU application unit of this
  # directory. The receiver's side and the ingress see the whole include path.
  add_executable(du_gnb "${OCUDU_GNB_SOURCE}" replay_unit.cpp phy_handoff.cpp
    "${CMAKE_CURRENT_SOURCE_DIR}/../ingress/upper_phy_grid.cpp" $<TARGET_OBJECTS:du_scheduler_side>
    $<TARGET_OBJECTS:du_scheduler_attach>)
  target_include_directories(du_gnb PRIVATE ${OCUDU_GNB_INCLUDES})
  target_compile_definitions(du_gnb PRIVATE ISAC_SYMBOL_MAKE_DU_LOW=${OCUDU_GNB_SYMBOL_MAKE_DU_LOW})
  target_link_libraries(du_gnb PRIVATE du_session ingress_core grant_core replay_core ocudu_gnb_app)
  # The two places the binding enters: every call of these two functions of the pinned source
  # reaches the function of the adapter first (du_high_wrap.cpp, phy_handoff.cpp). The second is
  # the function that makes the DU low, and not the one that makes the O-DU low around it: the
  # upper PHY accepts the notifier of its results once, the O-DU low connects it, and the binding
  # has to be in that connection (du_low_tap.h).
  target_link_options(du_gnb PRIVATE
    "-Wl,--wrap=${OCUDU_GNB_SYMBOL_MAKE_DU_HIGH}" "-Wl,--wrap=${OCUDU_GNB_SYMBOL_MAKE_DU_LOW}")
  # The link map says which members of which archives the linker pulled: the test below reads it.
  target_link_options(du_gnb PRIVATE "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/du_gnb.map")
  if(ISAC_O3_ROUTE)
    if(NOT "ENABLE_CUDA" IN_LIST OCUDU_GNB_CXX_DEFINES)
      message(FATAL_ERROR "ISAC_O3_ROUTE needs a gNB of an OCUDU build with ENABLE_CUDA: the estimate is produced on the device.")
    endif()
    # The capture core of Sprint 5.2 and its device side, observer/estimate_tap.h, as pilot_ls uses them.
    find_package(CUDAToolkit REQUIRED)
    target_include_directories(du_gnb SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_include_directories(du_gnb PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../observer")
    target_compile_definitions(du_gnb PRIVATE ISAC_O3_ROUTE)
    target_link_libraries(du_gnb PRIVATE estimate_core)
    # Workshop step I-04: the device side of the observer pool. A run whose environment names an
    # observer plan publishes the estimate of every admitted grant to a ring while the DU runs.
    target_sources(du_gnb PRIVATE soak/ring_handoff.cpp)
    target_link_libraries(du_gnb PRIVATE obs_pool)
    set(DU_RUNTIME_LINKED OFF)
    foreach(item IN LISTS OCUDU_GNB_LINK_ITEMS OCUDU_GNB_ARCHIVES)
      if(item MATCHES "cudart")
        set(DU_RUNTIME_LINKED ON)
      endif()
    endforeach()
    if(NOT DU_RUNTIME_LINKED)
      target_link_libraries(du_gnb PRIVATE CUDA::cudart)
    endif()
  endif()

  # The upstream symbols of the scheduler's side, printed for the receipt of the build.
  add_executable(du_scheduler_symbols tools/du_scheduler_symbols.cpp $<TARGET_OBJECTS:du_scheduler_side>)
  target_compile_options(du_scheduler_symbols PRIVATE ${OCUDU_GNB_CXX_FLAGS})
  if(OCUDU_GNB_CXX_DEFINES)
    target_compile_definitions(du_scheduler_symbols PRIVATE ${OCUDU_GNB_CXX_DEFINES})
  endif()
  target_include_directories(du_scheduler_symbols PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${DU_NO_PHY_INCLUDES})
  target_link_libraries(du_scheduler_symbols PRIVATE du_session ingress_core grant_core replay_core ocudu_gnb_app)
  # Its objects hold the function that stands in front of make_du_high, so it is linked as the DU is.
  target_link_options(du_scheduler_symbols PRIVATE "-Wl,--wrap=${OCUDU_GNB_SYMBOL_MAKE_DU_HIGH}")

  add_test(NAME du_scheduler_side_without_phy_headers COMMAND du_scheduler_symbols --check ${DU_NO_PHY_MIRRORS})
  set_tests_properties(du_scheduler_side_without_phy_headers PROPERTIES
    PASS_REGULAR_EXPRESSION "du_scheduler_symbols: no header of a PHY on the include path of the scheduler's side")
  # The same from what the compiler read: no dependency of those objects lies under ocudu/phy.
  add_test(NAME du_scheduler_side_dependencies COMMAND ${CMAKE_COMMAND}
    "-DOBJECT_DIR=${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/du_scheduler_side.dir"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/no_phy_headers.cmake")
  set_tests_properties(du_scheduler_side_dependencies PROPERTIES
    PASS_REGULAR_EXPRESSION "no_phy_headers: [0-9]+ dependency file.s. of the scheduler's side name [0-9]+ header.s. of the pinned source and none under ocudu/phy")
  add_test(NAME du_scheduler_symbols_list COMMAND du_scheduler_symbols)
  set_tests_properties(du_scheduler_symbols_list PROPERTIES PASS_REGULAR_EXPRESSION "ocudu::ul_sched_info")

  # The one connection of the upper PHY's results. The DU low of the adapter (du_low_tap.h) is
  # run against the class of the pinned source that refuses a second connection, as the archive
  # of the receiver build defines it: no source of the pinned tree is compiled here. Its header
  # is not a public one, and it is read from the source the gNB was built from.
  get_filename_component(DU_PIN_ROOT "${OCUDU_GNB_SOURCE}" DIRECTORY)
  get_filename_component(DU_PIN_ROOT "${DU_PIN_ROOT}" DIRECTORY)
  get_filename_component(DU_PIN_ROOT "${DU_PIN_ROOT}" DIRECTORY)
  if(NOT EXISTS "${DU_PIN_ROOT}/lib/phy/upper/upper_phy_rx_results_notifier_wrapper.h")
    message(FATAL_ERROR "The source of the gNB has no lib/phy/upper/upper_phy_rx_results_notifier_wrapper.h: the "
                        "upper PHY of the pinned source connects its results another way, and du_low_tap.h must "
                        "be looked at again.")
  endif()
  add_executable(du_low_tap_test tests/du_low_tap_test.cpp)
  target_include_directories(du_low_tap_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" ${OCUDU_GNB_INCLUDES} "${DU_PIN_ROOT}")
  target_link_libraries(du_low_tap_test PRIVATE ocudu_gnb_app)
  set(DU_LOW_TAP_CASES connects_once forwards_everything second_connection_is_fatal)
  foreach(case IN LISTS DU_LOW_TAP_CASES)
    add_test(NAME du_low_tap_${case} COMMAND du_low_tap_test ${case})
    set_tests_properties(du_low_tap_${case} PROPERTIES
      PASS_REGULAR_EXPRESSION "du_low_tap_test: ${case}: passed")
  endforeach()
  # The scheduler of du_gnb is the corrected one: the object of the corrected copy is in the
  # link, and the member of the scheduler's archive that it stands for is not.
  add_test(NAME du_gnb_links_the_corrected_scheduler COMMAND ${CMAKE_COMMAND}
    "-DMAP=${CMAKE_CURRENT_BINARY_DIR}/du_gnb.map" "-DARCHIVE=${OCUDU_SCHED_ARCHIVE}" "-DMEMBER=${OCUDU_SCHED_MEMBER}"
    "-DOBJECTS=$<TARGET_OBJECTS:du_scheduler_attach>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/linked_member.cmake")
  set_tests_properties(du_gnb_links_the_corrected_scheduler PROPERTIES
    PASS_REGULAR_EXPRESSION "linked_member: the link holds the corrected object and not the member")
  # The executable starts and names itself as the gNB of the pinned source. It starts no DU.
  add_test(NAME du_gnb_version COMMAND du_gnb --version)
  set_tests_properties(du_gnb_version PROPERTIES PASS_REGULAR_EXPRESSION "OCUDU 5G gNB version")
  # Without a plan it says that nothing of the adapter stands between its parts.
  add_test(NAME du_gnb_without_plan COMMAND ${CMAKE_COMMAND} -E env --unset=ISAC_DU_PLAN $<TARGET_FILE:du_gnb> --version)
  set_tests_properties(du_gnb_without_plan PROPERTIES
    PASS_REGULAR_EXPRESSION "du_gnb: split monolithic, no plan")
  # A plan that cannot be read starts no DU.
  add_test(NAME du_gnb_refuses_a_missing_plan
    COMMAND ${CMAKE_COMMAND} -E env ISAC_DU_PLAN=/nonexistent/plan.json $<TARGET_FILE:du_gnb> --version)
  set_tests_properties(du_gnb_refuses_a_missing_plan PROPERTIES
    PASS_REGULAR_EXPRESSION "du_gnb: cannot read the plan")
endif()
