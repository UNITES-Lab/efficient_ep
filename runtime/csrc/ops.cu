#include "profiler.h"
#include "moe_workload.h"
#include "pre_dispatch.h"
#include "post_dispatch.h"
#include "dispatch_fusion.h"

#include <torch/extension.h>


namespace hexa_moe {

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "build_vector",
      &build_vector,
      "Build the vector (Activation Pattern) used for MoE profiling."
  );
  m.def(
      "build_graph",
      &build_graph,
      "Build the graph (Co-Activation Pattern) used for MoE profiling."
  );
  m.def(
      "build_workload_vector",
      &build_workload_vector,
      "Build the workload vector (per-expert token counts) used for MoE load balancing."
  );
  m.def(
      "pre_dispatch_build_bool_map",
      &pre_dispatch_build_bool_map,
      "Build the bool map (pre-dispatch) used for MoE pre-dispatch."
  );
  m.def(
      "pre_dispatch_build_data_volume",
      &pre_dispatch_build_data_volume,
      "Build the data volume (pre-dispatch) used for MoE pre-dispatch."
  );
  m.def(
      "post_dispatch_build_bool_mapping",
      &post_dispatch_build_bool_mapping,
      "Build the bool mapping (post-dispatch) used for MoE post-dispatch."
  );
  m.def(
      "dispatch_fuse_payload",
      &dispatch_fusion::dispatch_fuse_payload,
      "Fuse hidden/topk/routing_weights to one bf16 payload for dispatch all-to-all."
  );
  m.def(
      "dispatch_unfuse_payload",
      &dispatch_fusion::dispatch_unfuse_payload,
      "Unfuse bf16 payload back to hidden/topk/routing_weights after dispatch all-to-all."
  );
}

}  // namespace hexa_moe