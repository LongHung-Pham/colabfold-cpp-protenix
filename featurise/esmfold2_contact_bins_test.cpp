// CPU-only: c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/esmfold2_contact_bins_test.cpp -ldl -o /tmp/esmfold2_contact_bins_test
#include "esmfold2_export.h"
#include <cassert>
#include <filesystem>
#include <iostream>
using namespace lf;
namespace fs = std::filesystem;

int main() {
  char temporary[] = "/tmp/esmfold2-contact-bins-XXXXXX";
  assert(mkdtemp(temporary));
  const fs::path root = temporary;
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  auto run = [&](const fs::path& bundle, int bins) {
    std::vector<std::string> args = {"unused-output", "--sequence=NLYIQWLKDGGPSSGRPPPS"};
    if (!bundle.empty()) args.push_back("--weights=" + bundle.string());
    const auto out = exportEsmfold2(Args(args));
    bool metadata = false, contacts = false;
    for (const auto& entry : out.entries.list) {
      if (entry.name == "meta/contactBinsFor") { assert(entry.value == std::to_string(bins)); metadata = true; }
      if (entry.name == "contact_bins") {
        assert(entry.size() == 400);
        for (size_t i = 0; i < entry.size(); ++i) {
          int value; std::memcpy(&value, (const char*)entry.data() + i * sizeof(int), sizeof(int));
          assert(value == (bins == 64 ? 19 : 15));
        }
        contacts = true;
      }
    }
    assert(metadata && contacts);
  };
  auto refuse = [&](const fs::path& bundle, const std::string& reason) {
    bool refused = false;
    try { run(bundle, 128); }
    catch (const std::runtime_error& e) { refused = std::string(e.what()).find(reason) != std::string::npos; }
    assert(refused);
  };
  run({}, 128);
  for (const auto& model : std::map<std::string, int>{{"esmfold2",64}, {"esmfold2_1",64},
       {"esmfold2_fast",64}, {"esmfold2_1_fast",64}, {"esmfold2_lm300m",128}, {"esmfold2_lm600m",128}}) {
    for (const std::string suffix : {".bin.zst", ".int8.bin.zst"}) {
      const auto dir = root / (model.first + suffix);
      fs::create_directory(dir);
      std::ofstream(dir / (model.first + suffix));  // deliberately empty; no raw cache
      run(dir, model.second);
    }
  }
  for (const std::string name : {"x", "weights.dat"}) {
    std::ofstream(root / name);
    const auto dir = root / (name + "-alias"); fs::create_directory(dir);
    fs::create_symlink(root / name, dir / "esmfold2.bin.zst");
    refuse(dir, "a selected checkpoint must end in .bin.zst");
  }
  const auto dir = root / "selection"; fs::create_directory(dir);
  refuse(dir, "holds neither af3-any-model's checkpoint");   // (weights_dir.h, before the walk asks)
  std::ofstream(dir / "unknown.bin.zst"); refuse(dir, "no known ESMFold2 distogram width");
  fs::remove(dir / "unknown.bin.zst");
  std::ofstream(dir / "esmfold2.bin.zst");
  fs::create_symlink(root / "esmfold2_lm300m.int8.bin.zst" / "esmfold2_lm300m.int8.bin.zst", dir / "selected.bin.zst");
  refuse(dir, "more than one *.bin.zst");
  for (const auto& selected : std::map<std::string, int>{{"esmfold2.bin.zst",64}, {"selected.bin.zst",128}}) {
    std::ofstream(dir / ".source") << "https://example.invalid/" << selected.first;
    run(dir, selected.second);
  }
  std::ofstream(dir / ".source") << "https://example.invalid/absent.bin.zst\n"; refuse(dir, "more than one *.bin.zst");
  // a LocalFold page bundle (a manifest.json and its shards) is not read any more: refused as holding no checkpoint
  const auto page = root / "page-bundle"; fs::create_directory(page);
  std::ofstream(page / "manifest.json") << R"({"trunk":{"distogramBins":64}})";
  refuse(page, "a LocalFold bundle, which is no longer read");
  std::cout << "ESMFold2 selected-checkpoint contact bins passed without weights or raw caches\n";
}
