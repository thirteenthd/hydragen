# engine/cmake/hydragen_v2.cmake - the clean-sheet HydraGen v2 core (doc/designs/v007-hydragen-engine.md, §306).
#
# THE BOUNDARY, ENFORCED HERE: `hydragen_v2_core` links Strata's low-level model/pack/kernel/cache libraries
# (`strata_core`, `strata_kernels`, `strata_artifact`) and NOTHING that carries the abandoned generation /
# verification / drafting pipeline.  `strata_engine` is deliberately absent: it is the library that contains
# `verify.cpp`, `mtp.cpp` and `dflash2.cpp`.  Where the composition layer is needed it is compiled into this
# target from the specific keep-list sources, never by linking the library that also holds the abandoned ones.
#
# A macro, like every block in strata_gpu_engine.cmake: it runs in CMakeLists.txt's scope, so
# `_strata_gpu_include_directories` and `_strata_gpu_runtime_target` are the ones that macro set.
macro(hydragen_v2_engine)
if(STRATA_ENABLE_CUDA)
  # `vmm.cpp` is compiled into this target rather than reached through `strata_engine`: it is the keep-list VMM
  # primitive (the entry-point query and `VmmRange`), while `strata_engine` is the library that also holds the
  # abandoned `verify.cpp`, `mtp.cpp` and `dflash2.cpp`.
  #
  # The same rule covers the model tier M1a-2 wires up.  `expert_source.cpp` is the CPU expert arena, and its
  # own dependency closure is listed with it - `remote_experts.cpp` / `remote_expert_opt.cu` / `peer_experts.cpp`
  # (the expert sources that live on another device), `expert_cache.cpp` (slot storage + residency table),
  # `native_dense.cpp` / `native_head.cpp` (native projections, embed, output head), and
  # `conversation_memory.cpp` (the host-memory probe the arena sizes itself against).  Every one is a keep-list
  # cache/model primitive; NONE is the generation, verification or drafting pipeline - `layer.cpp`, `session.cpp`,
  # `verify.cpp`, `mtp.cpp` and `dflash2.cpp` stay out, and `strata_engine` stays out of the link line entirely.
  set(HYDRAGEN_V2_SOURCES src/core/vmm.cpp src/hydragen/vram_pool.cpp src/hydragen/paged_kv.cpp
      src/hydragen/state_io_service.cpp src/hydragen/basin_kv.cpp
      src/core/expert_cache.cpp src/core/expert_source.cpp src/core/remote_experts.cpp
      src/core/remote_expert_opt.cu src/core/peer_experts.cpp src/core/conversation_memory.cpp
      src/core/native_dense.cpp src/core/native_head.cpp)
      # KEEP-LIST RESCISSION (coordinator ruling msg_7ce1ecc3ad61, 2026-12-03; architect concurrence
      # msg_be6b8853bba3): `layer.cpp` is OUT.  The measured chain: the iq3_xxs pack records the GDN/QSA dense
      # projections as shape-only rows (dst_bytes 0), layer.cpp:258 calls plane_ptrs unconditionally and latches
      # "the planes add up to 0 B" - the shipped engine never drives native packs through layer.cpp (the
      # generate.cpp native_pack gates); its decode runs entirely through the Verifier's kernel sequence.  M1a-3
      # therefore composes natively in engine/src/hydragen/composition.cpp against the allowed strata_kernels
      # closure, with verify.cpp read-only as documentation, never linked or patched.  No core composition source
      # from src/core/ enters this target; the composition lives entirely under engine/.
foreach(_hg_extra model_core.cpp step_executor.cpp bulk_prefill.cpp composition.cpp residency_service.cpp drafter_adapter.cpp dflash2_drafter.cpp dflash2_adapter.cpp mtp_adapter.cpp ngram_suffix_adapter.cpp hybrid_drafter_adapter.cpp lora_adapter.cpp lora_kernels.cu strata_loop_adapter.cu v2_kernels.cu dev_hit_plan.cu pf_ffn.cu pf_ple_batch.cu qwen4_exp_adapter.cpp qwen35_moe_adapter.cpp tap_recorder.cpp drafter_trainer.cu)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hydragen/${_hg_extra}")
      list(APPEND HYDRAGEN_V2_SOURCES src/hydragen/${_hg_extra})
    endif()
  endforeach()
  # §335-P2A FLAG LAW: src/hydragen/pf_ple_batch.cu (the chunk-wide PLE block) must compile with the same
  # FP flags as strata_kernels, whose per-token chain it is bitwise-identical to - strata_kernels carries
  # --use_fast_math (build.ninja FLAGS; engine/cmake/backends/cuda.cmake).  Without it the same source
  # shape compiles to div.rn / precise expf+sqrtf instead of div.approx / __expf / sqrt.approx (+FTZ) and
  # the PLE gate's argmax flips: unit A/B measured 16843/163840 norm elements diverging, a verbatim copy
  # of the reference source in a fast-math TU measured 0.  This flag lands on THIS file only - the rest of
  # hydragen_v2_core keeps its shipped codegen, so the default (env-unset) path stays byte-identical.
  set_source_files_properties(src/hydragen/pf_ple_batch.cu PROPERTIES
    COMPILE_OPTIONS "$<IF:$<BOOL:${STRATA_HIP_GFX906}>,,--use_fast_math>")
  add_library(hydragen_v2_core STATIC ${HYDRAGEN_V2_SOURCES})
  target_include_directories(hydragen_v2_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_include_directories(hydragen_v2_core PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(hydragen_v2_core PUBLIC strata_core strata_artifact strata_kernels_cpu ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target})
  # `strata_kernels` joins the link when the target calls a kernel - M1a-3's composition does (the paged QSA/
  # GDN/MoE sequence transcribed natively in engine/src/hydragen/composition.cpp, the gather/scatter in
  # v2_kernels.cu).  `strata_plan` stays for the staged-launch helpers; both measured against the d08ec81c
  # closure, and `strata_engine` still never appears: the composition calls the kernels directly, exactly as the
  # Verifier's windows do, and verify.cpp itself is never compiled into this target.
  option(HYDRAGEN_V2_KERNELS "link strata_kernels into hydragen_v2_core (M1: paged QSA/GDN kernels)" OFF)
  if(HYDRAGEN_V2_KERNELS)
    target_link_libraries(hydragen_v2_core PUBLIC strata_kernels strata_plan)
  endif()

  # The serve binary: the resident process serve/server.py drives over its line protocol.  Same core,
  # same boundary law - `strata_engine` is not on this link line either, and the serve loop is written in
  # engine/src/hydragen/ against the same objects the standalone harness drives.
  # §487 M7-C (Card 1.5): the TU and target drop the "v2" - the v2 core is the only engine this branch ships, so
  # the name carries no information the wrapper does not already have.  The core and test targets keep theirs.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hydragen/hydragen_serve.cpp")
    add_executable(hydragen_serve src/hydragen/hydragen_serve.cpp)
    target_include_directories(hydragen_serve PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(hydragen_serve PRIVATE hydragen_v2_core strata_artifact ${_strata_gpu_runtime_target})
    if(UNIX AND NOT APPLE)
      # Relocatable runtime library search path: RUNPATH "$ORIGIN;$ORIGIN/lib".
      # Leave BUILD_WITH_INSTALL_RPATH unset so dev/source builds keep toolkit paths appended;
      # release package builds pass -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON.
      set_target_properties(hydragen_serve PROPERTIES
        BUILD_RPATH "$ORIGIN;$ORIGIN/lib"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/lib")
      target_link_options(hydragen_serve PRIVATE -Wl,--enable-new-dtags)
    endif()
  endif()

  # The standalone test + microbench binary (§306 M0).  GPU runs are taken by hand under ~/g9/bench.lock, so
  # only the no-GPU unit half is registered with ctest.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/hydragen/hydragen_v2_core_test.cpp")
    add_executable(hydragen_v2_core_test src/hydragen/hydragen_v2_core_test.cpp)
    target_include_directories(hydragen_v2_core_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(hydragen_v2_core_test PRIVATE hydragen_v2_core strata_artifact ${_strata_gpu_runtime_target})
    if(STRATA_BUILD_TESTS)
      add_test(NAME hydragen_v2_core_unit COMMAND hydragen_v2_core_test --unit)
      set_tests_properties(hydragen_v2_core_unit PROPERTIES TIMEOUT 300)
    endif()
  endif()
endif()
endmacro()
