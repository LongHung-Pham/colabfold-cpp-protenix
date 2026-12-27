#include "bioemu2_features.h"
#include "bioemu2_steering.h"
#include "input_stereo.h"
#include <iostream>

static std::string input(const std::string& flags) {
  const std::string atoms = "data_TST\n_chem_comp.id TST\nloop_\n"
      "_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n"
      "_chem_comp_atom.pdbx_leaving_atom_flag\n_chem_comp_atom.pdbx_model_Cartn_x_ideal\n"
      "_chem_comp_atom.pdbx_model_Cartn_y_ideal\n_chem_comp_atom.pdbx_model_Cartn_z_ideal\n"
      "N1 N 0 N 0 0 0\nZN ZN 2 N 2 0 0\n#\nloop_\n_chem_comp_bond.atom_id_1\n"
      "_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n_chem_comp_bond.pdbx_aromatic_flag\n";
  return flags.empty() ? atoms + "ZN N1 SING N\n" : atoms +
      "_chem_comp_bond.pdbx_metal_coordination_flag\n_chem_comp_bond.pdbx_metal_pi_flag\nZN N1 SING N " + flags + "\n";
}

int main(int argc, char** argv) {
  try {
    int checks = 0;
    const std::vector<std::function<void(const std::string&)>> readers = {
      [](const auto& s) { (void)lf::parseCcdComponent(s, true); },
      [](const auto& s) { lf::input::validateStereo(lf::input::cif(s)); },
      [](const auto& s) { (void)lf::bioemu2::tier2::component(s); },
    };
    for (const auto& reader : readers) {
      for (const auto& flag : {"", "N N", "? ?", ". ."}) { reader(input(flag)); ++checks; }
      for (const auto& flag : {"Y N", "Y Y", "N Y", "Y ?", "bad N", "N bad"}) {
        bool refused = false;
        try { reader(input(flag)); }
        catch (const std::runtime_error& e) {
          refused = std::string(e.what()).find("metal") != std::string::npos &&
                    std::string(e.what()).find("component TST") != std::string::npos;
        }
        if (!refused) throw std::runtime_error("declared coordination was not refused");
        ++checks;
      }
      for (int i = 1; i < argc; ++i) {
        bool refused = false;
        try { reader(lf::input::read(argv[i])); }
        catch (const std::runtime_error& e) {
          refused = std::string(e.what()).find("declared metal coordination") != std::string::npos;
        }
        if (!refused) throw std::runtime_error("captured CCD was not explicitly refused");
        ++checks;
      }
    }
    // Ordinary readers keep the JavaScript dialect; structural admission above
    // refuses declared coordination before these shared feature helpers run.
    for (const auto& flag : {"", "Y N", "Y Y", "N Y", "Y ?", "bad N", "N bad"}) {
      const auto text = input(flag);
      (void)lf::parseCcdComponent(text);
      lf::input::validateStereo(lf::input::cif(text), false);
      (void)lf::bioemu2::ccdTemplate(text, "TST");
      (void)lf::bioemu2::isLeavingAtomDonor(text, {"N1"});
      ++checks;
    }
    if (argc > 1) {
      const auto mixedPath = std::string(argv[1]) + ".mixed-test.cif";
      { std::ofstream mixed(mixedPath); mixed << input("") << '\n' << lf::input::read(argv[1]); }
      // Indexing a shared dictionary must not reject unrelated flagged entries.
      const auto requested = lf::ccdFileText(mixedPath, "TST");
      for (const auto& reader : readers) { reader(requested); ++checks; }
    }
    const auto ordinary = lf::parseCcdComponent(input(""));
    const auto negative = lf::parseCcdComponent(input("N N"));
    if (ordinary.bonds.size()!=1 || negative.bonds.size()!=1 || ordinary.bonds[0].order!=1
        || negative.bonds[0].order!=1 || ordinary.atoms[1].charge!=2 || negative.atoms[1].charge!=2)
      throw std::runtime_error("ordinary CCD chemistry changed");
    std::cout << checks << " boundary checks passed; ordinary single bond/charge unchanged\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
