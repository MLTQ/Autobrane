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

  std::cerr << "Usage: autobrane-ctl [status|hardware|models|load <id>|swap <id>|unload|bundles]\n";
  return 1;
}
