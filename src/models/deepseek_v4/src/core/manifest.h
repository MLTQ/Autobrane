#pragma once

#include <string>
#include <vector>

#include "whalord/config.h"

namespace whalord {

// Loads a `deepseek-v41-lamq-v1` manifest.json, resolves striped per-layer expert files across
// `extra_search_dirs` (e.g. multiple NVMe mountpoints), and optionally applies a Whalord
// Hot-MXFP4 overlay manifest (`hot_overlay_json`) that upgrades individual hot experts to
// native MXFP4 + sets their L1 pin flag!
ManifestInfo load_manifest(
    const std::string& model_dir,
    const std::vector<std::string>& extra_search_dirs = {},
    const std::string& hot_overlay_json = "",
    std::size_t max_hot_entries = 0);  // 0 = all entries in overlay JSON

// Applies a Hot-MXFP4 overlay manifest JSON onto an already-loaded ManifestInfo.
// Overlay JSON schema:
// {
//   "format": "whalord-hot-mxfp4-v1",
//   "data_file": "hot_mxfp4_experts.bin",
//   "stride_bytes": 18800640,
//   "aligned_stride_bytes": 18804736,  // optional 4KiB aligned stride for O_DIRECT
//   "entries": [ { "layer": 14, "expert": 127, "slot": 0, "pin_l1": true }, ... ]
// }
std::size_t apply_hot_mxfp4_overlay(
    ManifestInfo& manifest,
    const std::string& overlay_json_path,
    std::size_t max_hot_entries = 0);

}  // namespace whalord
