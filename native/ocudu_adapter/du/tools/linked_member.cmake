# Reads the link map of du_gnb and fails unless the corrected source of the pinned scheduler is
# in the link and the member of the scheduler's archive that it stands for is not
# (Sprint 5.1, selector du_grants).
#
#     cmake -DMAP=<link map> -DARCHIVE=<archive> -DMEMBER=<member> -DOBJECTS=<object> -P linked_member.cmake
#
# du_gnb links the object of the corrected copy as an object. The object defines every symbol
# that the member of the archive defines, so the linker has no reason to pull the member, and a
# link that pulled it would stop on a second definition. This check reads what the linker wrote
# about the link it made, and says so in one line.
foreach(name IN ITEMS MAP ARCHIVE MEMBER OBJECTS)
  if(NOT ${name})
    message(FATAL_ERROR "linked_member: ${name} is not set")
  endif()
endforeach()
if(NOT EXISTS "${MAP}")
  message(FATAL_ERROR "linked_member: the linker wrote no map to ${MAP}")
endif()
list(LENGTH OBJECTS count)
if(NOT count EQUAL 1)
  message(FATAL_ERROR "linked_member: ${count} corrected objects were named, and the correction is one source")
endif()
list(GET OBJECTS 0 object)
# A map names an object as the link line does, from the directory of its target on.
string(REGEX REPLACE "^.*/(CMakeFiles/.*)$" "\\1" object_name "${object}")
get_filename_component(archive_name "${ARCHIVE}" NAME)
file(READ "${MAP}" content)
# The member as a map names it: the archive, then the member in parentheses.
string(FIND "${content}" "${archive_name}(${MEMBER})" member_at)
if(NOT member_at EQUAL -1)
  message(FATAL_ERROR "linked_member: the linker pulled ${MEMBER} out of ${archive_name}: du_gnb holds the scheduler "
                      "of the pinned source in that function, and not the corrected one")
endif()
string(FIND "${content}" "${archive_name}(" archive_at)
if(archive_at EQUAL -1)
  message(FATAL_ERROR "linked_member: the map names no member of ${archive_name}: it is no map of a link against "
                      "the scheduler of the pinned source, and the check read nothing")
endif()
string(FIND "${content}" "${object_name}" object_at)
if(object_at EQUAL -1)
  message(FATAL_ERROR "linked_member: the map does not name the corrected object ${object}")
endif()
message("linked_member: the link holds the corrected object and not the member ${MEMBER} of ${archive_name}")
