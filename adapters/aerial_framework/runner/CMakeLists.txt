# The timed runner of workshop step I-10 (docs/interfaces/FRAMEWORK_PUSCH.md of the repository that adds it).
#
# This directory is no part of the pinned Aerial Framework. A recorded patch adds it to a copy of the pinned
# tree as ran/runtime/isac_ws, with one add_subdirectory line at the end of ran/runtime/CMakeLists.txt, and
# changes no source file of the Framework: the tree of the pin builds as a top-level project alone and
# packages none of its libraries, so a project outside it cannot find them.
#
# The runner links the helper of the pin's own benchmark, pusch_test_utils, which exists where the tests of
# the pin are built.
if(NOT BUILD_TESTING OR NOT TARGET pusch_test_utils)
    message(STATUS "isac_ws: the tests of the pin are not built, and ws_pusch_runner needs their helper")
    return()
endif()

add_executable(ws_pusch_runner ws_pusch_runner.cpp)
target_include_directories(ws_pusch_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ws_pusch_runner PRIVATE framework::options pusch_test_utils)

# The paced loop alone, with no GPU: the unit vectors that the unit gate of the step also builds on the host.
add_executable(ws_schedule_test ws_schedule_test.cpp)
target_include_directories(ws_schedule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME ws_schedule_test COMMAND ws_schedule_test)
