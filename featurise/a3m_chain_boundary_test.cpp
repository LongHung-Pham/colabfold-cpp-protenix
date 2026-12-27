// c++ -std=c++17 featurise/a3m_chain_boundary_test.cpp -o /tmp/a3m_test && /tmp/a3m_test
#include "chai_msa.h"
#include "search.h"
#include <cassert>
using namespace lf;

int main() {
  const std::vector<std::string> chains = {
    ">q\nAC\n>sp|P1|A_HUMAN\nAVde\n>other\nAqCde\n",
    ">q\nFG\n>sp|P2|B_HUMAN\nFH\n>other\nghFI\n>last\nFHij\n"
  };
  const auto merged = mergeRowAlignedChainA3ms(chains);
  const auto b = parseA3m(chaiSplitMerged(merged, {2, 2}, {1, 2})[1]);
  // Only B's own leading insertion counts. Its final suffix matters for deduplication.
  assert(b.deletions.at(1)[0] == 0 && b.deletions.at(2)[0] == 2);
  assert(b.raw.at(3) == "FHij");
  assert(parseA3m(merged).raw.at(2) == "AqCghFI");

  std::string paired;
  const bool ok = pairA3msBySpecies(chains, false, {}, paired);
  assert(ok && parseA3m(paired).raw.at(1) == "AVFH");
  for (auto model : {"monomer", "multimer"}) {
    const auto a = parseA3m(search::mergeFor(model, chains));
    assert(std::find(a.raw.begin(), a.raw.end(), "AV--") != a.raw.end());
    assert(a.raw.back() == "--FHij");
  }
}
