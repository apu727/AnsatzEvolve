set (TestsToRun
  EndtoEndTests.cpp
  FusedEvolveTests.cpp
  HamiltonianApplyTests.cpp
  LoadFilesTests.cpp
)
create_test_sourcelist (Tests linalgTestsCMAKE.cpp ${TestsToRun})

# add the executable
add_executable (AnsatzEvolveTests ${Tests}
  TestUtil.hpp
  )

add_dependencies(AllTests AnsatzEvolveTests)


target_include_directories(AnsatzEvolveTests PUBLIC ../)
target_link_libraries(AnsatzEvolveTests AnsatzSynthInterface)
target_compile_options(AnsatzEvolveTests PRIVATE "${ANSATZEVOLVE_CXX_FLAGS}")
target_compile_definitions(AnsatzEvolveTests PRIVATE ANSATZEVOLVE_RESOURCE_DIR="${PROJECT_SOURCE_DIR}/tests/Resources")
target_compile_definitions(AnsatzEvolveTests PRIVATE ANSATZEVOLVE_HAMS_DIR="${PROJECT_SOURCE_DIR}/../Hams")

# Add all the ADD_TEST for each test
foreach (t ${TestsToRun})
  get_filename_component (TName ${t} NAME_WE)
  add_test (NAME ${TName} COMMAND AnsatzEvolveTests ${TName})
endforeach ()

# Run the apply tests with several thread counts so the per thread ranges change
foreach (nt 1 3 7 16)
  add_test(NAME HamiltonianApplyTests_T${nt} COMMAND AnsatzEvolveTests HamiltonianApplyTests)
  set_tests_properties(HamiltonianApplyTests_T${nt} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=${nt}")
endforeach()
