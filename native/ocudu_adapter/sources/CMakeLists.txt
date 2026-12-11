# Workshop step I-09 (channel_sources): the transmit grids of the six further sensing sources, from
# the generators of the pin.
#
# This directory builds from native/ocudu_adapter/CMakeLists.txt alone, through
# scripts/native_adapter.py: source_fixture links the channel application core of replay/, for its
# hash, and the accepted OCUDU build, for the generators of SSB, PDSCH DM-RS, PDCCH DM-RS, NZP
# CSI-RS and PRS and for the DM-RS estimator of the PUCCH receiver. It holds no core of its own:
# the tool applies no channel and computes no estimate. The second implementation of every
# sequence is ocudu_cuda_isac.sensing.sources.further, in Python, and the replay of the step is
# offline. No tool of the demonstration links anything of this directory.
cmake_minimum_required(VERSION 3.18)

if(NOT TARGET ocudu_pin_fixture OR NOT TARGET replay_core)
  message(FATAL_ERROR "native/ocudu_adapter/sources is built from the adapter, behind replay/: "
                      "python scripts/native_adapter.py build")
endif()

# Compiled like grid_apply and srs_stage, with the flags of the pinned test and no other.
add_executable(source_fixture source_fixture.cpp)
target_link_libraries(source_fixture PRIVATE replay_core ocudu_pin_fixture)

add_test(NAME source_fixture_help COMMAND source_fixture --help)
set_tests_properties(source_fixture_help PROPERTIES PASS_REGULAR_EXPRESSION "--config FILE --output-dir DIR")
add_test(NAME source_fixture_refuses_missing_arguments COMMAND source_fixture --config)
set_tests_properties(source_fixture_refuses_missing_arguments PROPERTIES WILL_FAIL TRUE)
# Every generator at a built-in entry of 51 and of 273 blocks, and the unity proof of the PUCCH
# reference through the estimator of the pin. It asks for no device.
add_test(NAME source_fixture_self_test COMMAND source_fixture --self-test)
set_tests_properties(source_fixture_self_test PROPERTIES
  PASS_REGULAR_EXPRESSION "source_fixture self-test: all checks passed" FAIL_REGULAR_EXPRESSION "FAIL  ")
