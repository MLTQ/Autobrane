#pragma once

#include "autobrane/backend.h"
#include "autobrane/config.h"

#include <memory>

namespace autobrane {

std::unique_ptr<ModelBackend> create_deepseek_backend(const ProfileConfig& cfg);

}  // namespace autobrane
