#include <httplib.h>
#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  std::string host = "127.0.0.1";
  int port = 8010;
  std::string cmd = argc >= 2 ? argv[1] : "status";
  std::string arg = argc >= 3 ? argv[2] : "";

  httplib::Client cli(host, port);
  cli.set_read_timeout(300, 0);

  auto print_res = [](const httplib::Result& r) -> int {
    if (!r) {
      std::cerr << "Error: cannot reach autobrane-serve (" << httplib::to_string(r.error()) << ")\n";
      return 1;
    }
    try {
      std::cout << nlohmann::json::parse(r->body).dump(2) << "\n";
    } catch (...) {
      std::cout << r->body << "\n";
    }
    return (r->status >= 200 && r->status < 300) ? 0 : 1;
  };

  if (cmd == "status") return print_res(cli.Get("/status"));
  if (cmd == "hardware") return print_res(cli.Get("/v1/hardware"));
  if (cmd == "models") return print_res(cli.Get("/v1/models"));
  if ((cmd == "load" || cmd == "swap") && !arg.empty()) {
    return print_res(cli.Post("/swap/" + arg, "{}", "application/json"));
  }
  if (cmd == "unload" || cmd == "unload-all") {
    return print_res(cli.Post("/unload-all", "{}", "application/json"));
  }
  if (cmd == "bundles") return print_res(cli.Get("/v1/xenobrane/bundles"));
  if (cmd == "lora") {
    const std::string q = arg.empty() ? "/v1/lora" : ("/v1/lora?model=" + arg);
    return print_res(cli.Get(q));
  }
  if (cmd == "lora-load" && argc >= 4) {
    nlohmann::json body = {{"model", argv[2]}, {"path", argv[3]}, {"save_config", true}};
    for (int i = 4; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--scale" && i + 1 < argc) body["scale"] = std::stof(argv[++i]);
      else if (flag == "--mode" && i + 1 < argc) body["mode"] = argv[++i];
      else if (flag == "--dtype" && i + 1 < argc) body["dtype"] = argv[++i];
      else if (flag == "--reload") body["reload"] = true;
      else if (flag == "--no-reload") body["reload"] = false;
    }
    return print_res(cli.Post("/v1/lora/load", body.dump(), "application/json"));
  }
  if (cmd == "lora-scale" && argc >= 4) {
    nlohmann::json body = {{"model", argv[2]}, {"scale", std::stof(argv[3])}, {"save_config", true}};
    return print_res(cli.Post("/v1/lora/scale", body.dump(), "application/json"));
  }
  if (cmd == "lora-unload" && !arg.empty()) {
    nlohmann::json body = {{"model", arg}, {"save_config", true}};
    return print_res(cli.Post("/v1/lora/unload", body.dump(), "application/json"));
  }
  if (cmd == "lora-download" && !arg.empty()) {
    nlohmann::json body = {{"repo_id", arg}, {"auto_select", true}};
    if (argc >= 4) body["model"] = argv[3];
    return print_res(cli.Post("/v1/lora/download", body.dump(), "application/json"));
  }

  std::cerr << "Usage: autobrane-ctl [status|hardware|models|load <id>|swap <id>|unload|bundles|\n"
            << "                      lora [model]|lora-load <model> <path> [--scale X] [--mode runtime|merge] [--dtype auto|fp8|bf16]|\n"
            << "                      lora-scale <model> <scale>|lora-unload <model>|lora-download <hf_repo> [model]]\n";
  return 1;
}
