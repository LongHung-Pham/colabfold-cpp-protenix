// `--weights=<dir>`: every port's one name for a model's weights (since 2026-12-16), beside `--weights-dir=<dir>`, the
// cache those are downloaded into. The directory holds af3-any-model's checkpoint - one <model>*.bin.zst, as
// cpp/featurise/fetch.h keeps it - or, for the development oracles, a float32 export (model.idx). Which it is follows
// from what it holds; a directory holding both, or neither, is refused rather than guessed at.
// A second model a port reads beside its own is named the same way: ESMFold2's ESM-C tower `--esmc-weights=`, chai-1's
// ESM2 `--esm-weights=`.
// The old spellings (`--bundle=`, `--int8=`, `--fold-bundle=`, `--esmc-bundle=`, `--esm-bundle=`) are still read:
// every main rewrites them first (canonicalWeightsArgs), so no parser lists them.
#pragma once
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <stdexcept>
#include <string>

namespace lf {

// true: a float32 export (model.idx); false: af3-any-model's checkpoint (a *.bin.zst). Throws otherwise.
inline bool isFloat32Export(const std::string& dir) {
  struct stat st;
  const bool idx = !stat((dir + "/model.idx").c_str(), &st);
  const bool manifest = !stat((dir + "/manifest.json").c_str(), &st);
  bool blob = false;
  DIR* d = opendir(dir.c_str());
  if (!d) throw std::runtime_error("--weights=" + dir + ": no such directory");
  while (dirent* e = readdir(d)) {
    const std::string n = e->d_name;
    if (n.size() > 8 && !n.compare(n.size() - 8, 8, ".bin.zst")) blob = true;
  }
  closedir(d);
  if (idx && blob)
    throw std::runtime_error("--weights=" + dir + " holds both a float32 export (model.idx) and af3-any-model's checkpoint "
                             "(*.bin.zst): name a directory holding one");
  if (!idx && !blob)
    throw std::runtime_error("--weights=" + dir + " holds neither af3-any-model's checkpoint (*.bin.zst) nor a float32 "
                             "export (model.idx)" +
                             (manifest ? std::string(" - it is a LocalFold bundle, which is no longer read") : std::string()));
  return idx;
}

// The same, exiting with the message (for a main).
inline bool isFloat32ExportOrExit(const std::string& dir) {
  try { return isFloat32Export(dir); }
  // (_exit, not exit: cf-af2 --multi calls this on a lane thread while the others upload weights, and exit()'s static
  // destructors and CUDA teardown can hang on their locks)
  catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); fflush(nullptr); _exit(1); }
}

// An argument with an old weights spelling rewritten to its name; any other argument as it is.
inline std::string weightsFlag(const std::string& a) {
  static const std::pair<const char*, const char*> OLD[] = {
      {"--bundle=", "--weights="}, {"--int8=", "--weights="}, {"--fold-bundle=", "--weights="},
      {"--esmc-bundle=", "--esmc-weights="}, {"--esm-bundle=", "--esm-weights="}};
  for (const auto& [old, name] : OLD)
    if (!a.compare(0, strlen(old), old)) return name + a.substr(strlen(old));
  return a;
}

// argv with every old spelling rewritten in place. A weights flag given twice with different values (an old and a new
// spelling, say) is refused rather than one of them silently winning - within one command: `cf-af2 --multi` takes a
// command a model, separated by `::`, each naming its own weights (python/localfold/worker.py's "All 5").
inline void canonicalWeightsArgs(int argc, char** argv) {
  static std::deque<std::string> keep;
  std::map<std::string, std::string> seen;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "::")) { seen.clear(); continue; }
    std::string a = weightsFlag(argv[i]);
    if (a != argv[i]) { keep.push_back(a); argv[i] = keep.back().data(); }
    for (const char* name : {"--weights=", "--esmc-weights=", "--esm-weights="}) {
      if (a.compare(0, strlen(name), name)) continue;
      auto [it, fresh] = seen.emplace(name, a);
      if (!fresh && it->second != a) {
        fprintf(stderr, "%s is given twice (%s and %s): give it once\n", name, it->second.c_str(), a.c_str());
        exit(1);
      }
    }
  }
}

}  // namespace lf
