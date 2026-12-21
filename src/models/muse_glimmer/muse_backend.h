#pragma once

#include "autobrane/backend.h"

#include <memory>

namespace autobrane {

std::unique_ptr<ModelBackend> create_muse_backend(const ProfileConfig& cfg);

}  // namespace autobrane
