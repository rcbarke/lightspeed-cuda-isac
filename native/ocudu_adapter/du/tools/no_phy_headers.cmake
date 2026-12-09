# Reads the dependency files that the compiler wrote for the scheduler's side of the grant binding
# and fails when one of them names a header under ocudu/phy (Sprint 5.1, selector du_grants).
#
#     cmake -DOBJECT_DIR=<directory of the objects> -P no_phy_headers.cmake
#
# The include path of that side has no ocudu/phy, so an include by name cannot find one. A header
# that reaches one through a relative path would still be found, and this check sees it.
if(NOT OBJECT_DIR OR NOT IS_DIRECTORY "${OBJECT_DIR}")
  message(FATAL_ERROR "no_phy_headers: OBJECT_DIR does not name a directory")
endif()
file(GLOB dependency_files "${OBJECT_DIR}/*.o.d")
if(NOT dependency_files)
  file(GLOB dependency_files "${OBJECT_DIR}/depend.internal" "${OBJECT_DIR}/depend.make")
endif()
set(read 0)
set(named 0)
foreach(dependency_file IN LISTS dependency_files)
  # The whole file as one string: its lines end in a backslash, which a list would join.
  file(READ "${dependency_file}" content)
  string(REGEX MATCHALL "[^ \t\r\n]*/ocudu/phy/[^ \t\r\n]*" found "${content}")
  if(found)
    list(GET found 0 first)
    message(FATAL_ERROR "no_phy_headers: ${dependency_file} names a header of a PHY: ${first}")
  endif()
  string(REGEX MATCHALL "/ocudu/(mac|scheduler|du|ran)/" upstream "${content}")
  list(LENGTH upstream count)
  if(count GREATER 0)
    math(EXPR read "${read} + 1")
  endif()
  math(EXPR named "${named} + ${count}")
endforeach()
if(read EQUAL 0 OR named EQUAL 0)
  message(FATAL_ERROR "no_phy_headers: ${OBJECT_DIR} holds no dependency file that names a header of the pinned source: "
                      "the check read nothing")
endif()
message("no_phy_headers: ${read} dependency file(s) of the scheduler's side name ${named} header(s) of the pinned "
        "source and none under ocudu/phy")
