#include <httplib.h>
#include <nlohmann/json.hpp>

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  std::string host = "127.0.0.1";
  int port = 8010;
  std::vector<std::string> pos;
  auto print_usage = [](std::ostream& os) {
    os << "Usage: autobrane-ctl [--host H] [--port P]\n"
       << "         [status|hardware|models|load <id>|swap <id>|unload|bundles|\n"
       << "          lora [model]|lora-load <model> <path> [--scale X] [--mode runtime|merge] [--dtype auto|fp8|bf16]|\n"
       << "          lora-scale <model> <scale>|lora-unload <model>|lora-download <hf_repo> [model]|\n"
       << "          loop [model]|loop-set <model> <passes> [--breath 0|3] [--beta X] [--mode 0|1] [--alpha-id X] [--bridge <path>] [--clear-bridge] [--save]|\n"
       << "          loop-calibrate [model] [--passes 6] [--beta 0.30] [--rank 256] [--mode 0|1] [--alpha-id 0.0] [--no-apply] [--save]|\n"
       << "          affects [model]|affects-runners [model]|\n"
       << "          affects-import <model> (--runner qwunner|lechatonfat | --dir <path> | --file <path>) [--slugs a,b] [--no-overwrite] [--apply-strengths] [--no-state]|\n"
       << "          affects-export <model> (--runner qwunner|lechatonfat | --dir <path> | --file <path>) [--slugs a,b] [--no-overwrite] [--no-state] [--single]]\n";
  };

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      print_usage(std::cout);
      return 0;
    }
    if (a == "--host" && i + 1 < argc) {
      host = argv[++i];
    } else if (a == "--port" && i + 1 < argc) {
      try {
        port = std::stoi(argv[++i]);
      } catch (...) {
        std::cerr << "Error: invalid --port value\n";
        return 1;
      }
    } else {
      pos.push_back(a);
    }
  }

  const std::string cmd = !pos.empty() ? pos[0] : "status";
  const std::string arg = pos.size() >= 2 ? pos[1] : "";

  auto dump_safe = [](const nlohmann::json& j, int indent = -1) {
    return j.dump(indent, ' ', false, nlohmann::json::error_handler_t::replace);
  };

  httplib::Client cli(host, port);
  cli.set_read_timeout(300, 0);

  auto print_res = [&dump_safe](const httplib::Result& r) -> int {
    if (!r) {
      std::cerr << "Error: cannot reach autobrane-serve (" << httplib::to_string(r.error()) << ")\n";
      return 1;
    }
    try {
      std::cout << dump_safe(nlohmann::json::parse(r->body), 2) << "\n";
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
  if (cmd == "lora-load" && pos.size() >= 3) {
    nlohmann::json body = {{"model", pos[1]}, {"path", pos[2]}, {"save_config", true}};
    for (std::size_t i = 3; i < pos.size(); ++i) {
      const std::string& flag = pos[i];
      if (flag == "--scale" && i + 1 < pos.size()) {
        try {
          body["scale"] = std::stof(pos[++i]);
        } catch (...) {
          std::cerr << "Error: invalid --scale float value\n";
          return 1;
        }
      } else if (flag == "--mode" && i + 1 < pos.size()) body["mode"] = pos[++i];
      else if (flag == "--dtype" && i + 1 < pos.size()) body["dtype"] = pos[++i];
      else if (flag == "--reload") body["reload"] = true;
      else if (flag == "--no-reload") body["reload"] = false;
    }
    return print_res(cli.Post("/v1/lora/load", dump_safe(body), "application/json"));
  }
  if (cmd == "lora-scale" && pos.size() >= 3) {
    float scale = 1.0f;
    try {
      scale = std::stof(pos[2]);
    } catch (...) {
      std::cerr << "Error: invalid scale float value\n";
      return 1;
    }
    nlohmann::json body = {{"model", pos[1]}, {"scale", scale}, {"save_config", true}};
    return print_res(cli.Post("/v1/lora/scale", dump_safe(body), "application/json"));
  }
  if (cmd == "lora-unload" && !arg.empty()) {
    nlohmann::json body = {{"model", arg}, {"save_config", true}};
    return print_res(cli.Post("/v1/lora/unload", dump_safe(body), "application/json"));
  }
  if (cmd == "lora-download" && !arg.empty()) {
    nlohmann::json body = {{"repo_id", arg}, {"auto_select", true}};
    if (pos.size() >= 3) body["model"] = pos[2];
    return print_res(cli.Post("/v1/lora/download", dump_safe(body), "application/json"));
  }
  if (cmd == "loop") {
    const std::string q = arg.empty() ? "/v1/loop" : ("/v1/loop?model=" + arg);
    return print_res(cli.Get(q));
  }
  if (cmd == "loop-set" && pos.size() >= 3) {
    int passes = 3;
    try {
      passes = std::stoi(pos[2]);
    } catch (...) {
      std::cerr << "Error: invalid passes integer\n";
      return 1;
    }
    nlohmann::json body = {{"model", pos[1]}, {"loop_passes", passes}};
    for (std::size_t i = 3; i < pos.size(); ++i) {
      const std::string& flag = pos[i];
      try {
        if (flag == "--breath" && i + 1 < pos.size()) body["breath_len"] = std::stoi(pos[++i]);
        else if (flag == "--beta" && i + 1 < pos.size()) body["breath_beta"] = std::stof(pos[++i]);
        else if (flag == "--mode" && i + 1 < pos.size()) body["breath_mode"] = std::stoi(pos[++i]);
        else if ((flag == "--alpha-id" || flag == "--alpha") && i + 1 < pos.size()) body["breath_alpha_id"] = std::stof(pos[++i]);
        else if (flag == "--bridge" && i + 1 < pos.size()) body["breath_bridge_path"] = pos[++i];
        else if (flag == "--clear-bridge") body["clear_bridge"] = true;
        else if (flag == "--save") body["save_config"] = true;
        else {
          std::cerr << "Error: unknown flag '" << flag << "' for loop-set\n";
          return 1;
        }
      } catch (...) {
        std::cerr << "Error: invalid value for " << flag << "\n";
        return 1;
      }
    }
    return print_res(cli.Post("/v1/loop", dump_safe(body), "application/json"));
  }
  if (cmd == "loop-calibrate") {
    nlohmann::json body = nlohmann::json::object();
    std::size_t start_i = 1;
    if (pos.size() >= 2 && pos[1].rfind("--", 0) != 0) {
      body["model"] = pos[1];
      start_i = 2;
    } else {
      body["model"] = "inkling";
    }
    for (std::size_t i = start_i; i < pos.size(); ++i) {
      const std::string& flag = pos[i];
      try {
        if (flag == "--passes" && i + 1 < pos.size()) body["loop_passes"] = std::stoi(pos[++i]);
        else if (flag == "--breath" && i + 1 < pos.size()) body["breath_len"] = std::stoi(pos[++i]);
        else if (flag == "--beta" && i + 1 < pos.size()) body["breath_beta"] = std::stof(pos[++i]);
        else if (flag == "--rank" && i + 1 < pos.size()) body["rank"] = std::stoi(pos[++i]);
        else if (flag == "--mode" && i + 1 < pos.size()) body["breath_mode"] = std::stoi(pos[++i]);
        else if ((flag == "--alpha-id" || flag == "--alpha") && i + 1 < pos.size()) body["breath_alpha_id"] = std::stof(pos[++i]);
        else if (flag == "--out" && i + 1 < pos.size()) body["output_path"] = pos[++i];
        else if (flag == "--no-apply") body["apply"] = false;
        else if (flag == "--save") body["save_config"] = true;
        else {
          std::cerr << "Error: unknown flag '" << flag << "' for loop-calibrate\n";
          return 1;
        }
      } catch (...) {
        std::cerr << "Error: invalid value for " << flag << "\n";
        return 1;
      }
    }
    return print_res(cli.Post("/v1/loop/calibrate", dump_safe(body), "application/json"));
  }

  auto split_csv = [](const std::string& csv) {
    nlohmann::json arr = nlohmann::json::array();
    std::size_t start = 0;
    while (start < csv.size()) {
      const std::size_t comma = csv.find(',', start);
      const std::string item =
          comma == std::string::npos ? csv.substr(start) : csv.substr(start, comma - start);
      if (!item.empty()) arr.push_back(item);
      if (comma == std::string::npos) break;
      start = comma + 1;
    }
    return arr;
  };

  if (cmd == "affects") {
    const std::string q = arg.empty() ? "/v1/steering" : ("/v1/steering?model=" + arg);
    return print_res(cli.Get(q));
  }
  if (cmd == "affects-runners") {
    const std::string q =
        arg.empty() ? "/v1/steering/runners" : ("/v1/steering/runners?model=" + arg);
    return print_res(cli.Get(q));
  }
  if (cmd == "affects-import" && pos.size() >= 3) {
    nlohmann::json body = {{"model", pos[1]}};
    for (std::size_t i = 2; i < pos.size(); ++i) {
      const std::string& flag = pos[i];
      if (flag == "--runner" && i + 1 < pos.size()) body["runner"] = pos[++i];
      else if (flag == "--dir" && i + 1 < pos.size()) body["source_dir"] = pos[++i];
      else if (flag == "--file" && i + 1 < pos.size()) body["file_path"] = pos[++i];
      else if (flag == "--state" && i + 1 < pos.size()) body["state_path"] = pos[++i];
      else if (flag == "--slugs" && i + 1 < pos.size()) body["slugs"] = split_csv(pos[++i]);
      else if (flag == "--no-overwrite") body["overwrite"] = false;
      else if (flag == "--apply-strengths") body["apply_strengths"] = true;
      else if (flag == "--no-state") body["include_state"] = false;
    }
    return print_res(cli.Post("/v1/steering/import", dump_safe(body), "application/json"));
  }
  if (cmd == "affects-export" && pos.size() >= 2) {
    nlohmann::json body = {{"model", pos[1]}};
    for (std::size_t i = 2; i < pos.size(); ++i) {
      const std::string& flag = pos[i];
      if (flag == "--runner" && i + 1 < pos.size()) body["runner"] = pos[++i];
      else if (flag == "--dir" && i + 1 < pos.size()) body["dest_dir"] = pos[++i];
      else if (flag == "--file" && i + 1 < pos.size()) body["file_path"] = pos[++i];
      else if (flag == "--state" && i + 1 < pos.size()) body["state_path"] = pos[++i];
      else if (flag == "--slugs" && i + 1 < pos.size()) body["slugs"] = split_csv(pos[++i]);
      else if (flag == "--no-overwrite") body["overwrite"] = false;
      else if (flag == "--no-state") body["write_state"] = false;
      else if (flag == "--single") body["bundle"] = false;
    }
    return print_res(cli.Post("/v1/steering/export", dump_safe(body), "application/json"));
  }

  print_usage(std::cerr);
  return 1;
}
