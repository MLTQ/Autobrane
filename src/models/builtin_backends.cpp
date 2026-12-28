#include "autobrane/backend.h"

#ifdef AUTOBRANE_ENABLE_CASCADE
#include "models/nemotron_cascade/cascade_backend.h"
#endif
#ifdef AUTOBRANE_ENABLE_MUSE
#include "models/muse_glimmer/muse_backend.h"
#endif
#ifdef AUTOBRANE_ENABLE_NEMOCHONK
#include "models/nemochonk/nemochonk_backend.h"
#endif
#ifdef AUTOBRANE_ENABLE_QWEN4
#include "models/qwen4/qwen4_backend.h"
#endif
#ifdef AUTOBRANE_ENABLE_DEEPSEEK
#include "models/deepseek_v4/deepseek_backend.h"
#endif
#ifdef AUTOBRANE_ENABLE_INKLING
#include "models/inkling/inkling_backend.h"
#endif
#ifdef AUTOBRANE_ENABLE_CHOIR
#include "models/choir/choir_backend.h"
#endif
#ifdef AUTOBRANE_ENABLE_DAUGHTER
#include "models/daughter/daughter_backend.h"
#endif

namespace autobrane {

void register_builtin_backends() {
  auto& reg = BackendRegistry::instance();
#ifdef AUTOBRANE_ENABLE_CASCADE
  reg.register_family("nemotron_cascade", create_cascade_backend);
#endif
#ifdef AUTOBRANE_ENABLE_MUSE
  reg.register_family("muse_glimmer", create_muse_backend);
#endif
#ifdef AUTOBRANE_ENABLE_NEMOCHONK
  reg.register_family("nemochonk", create_nemochonk_backend);
#endif
#ifdef AUTOBRANE_ENABLE_QWEN4
  reg.register_family("qwen4", create_qwen4_backend);
#endif
#ifdef AUTOBRANE_ENABLE_DEEPSEEK
  reg.register_family("deepseek_v4", create_deepseek_backend);
#endif
#ifdef AUTOBRANE_ENABLE_INKLING
  reg.register_family("inkling", create_inkling_backend);
#endif
#ifdef AUTOBRANE_ENABLE_CHOIR
  reg.register_family("choir", create_choir_backend);
  reg.register_family("braid", create_choir_backend);
#endif
#ifdef AUTOBRANE_ENABLE_DAUGHTER
  reg.register_family("daughter", create_daughter_backend);
#endif
}

}  // namespace autobrane
