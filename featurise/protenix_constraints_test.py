"""CPU feature and refusal checks for `protenix05_constraint`; no weights or GPU required."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from folding_input_test import BINARY, CIF, ROOT


def _base_job(sequences, constraints=None):
    job = {
        "name": "ptx_test",
        "modelSeeds": [7],
        "dialect": "alphafold3",
        "version": 4,
        "sequences": sequences,
    }
    if constraints is not None:
        job["constraints"] = constraints
    return job


class ProtenixConstraintsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.serial = 0

    def export(self, job, family="protenix05_constraint", flags=(), error=None):
        self.serial += 1
        job_path = self.root / f"job{self.serial}.json"
        job_path.write_text(json.dumps(job))
        out = self.root / f"features{self.serial}"
        command = [
            str(BINARY),
            "af3-featurise",
            str(out),
            "--no-weights",
            f"--family={family}",
            "--seed=7",
            f"--job={job_path}",
            *flags,
        ]
        if ccd := os.environ.get("LOCALFOLD_TEST_CCD"):
            command.append(f"--ccd={ccd}")
        result = subprocess.run(command, capture_output=True, text=True)
        if error is not None:
            self.assertNotEqual(result.returncode, 0, f"expected failure containing {error!r}, got rc=0")
            self.assertIn(error, result.stderr)
            return None
        self.assertEqual(result.returncode, 0, result.stderr)
        blob = (out / "model.bin").read_bytes()
        entries = {}
        meta = {}
        for line in (out / "model.idx").read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            kind, key, *values = parts
            if kind == "m":
                meta[key] = float(values[0]) if len(values) == 1 else values
            elif kind in ("t", "i"):
                offset, count = map(int, values)
                entries[key] = struct.unpack_from("<" + ("f" if kind == "t" else "i") * count, blob, 4 * offset)
        return entries, meta

    def test_unconstrained_job(self):
        job = _base_job([
            {"protein": {"id": "A", "sequence": "AGST", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
        ])
        entries, meta = self.export(job)
        self.assertEqual(meta["template.passes"], 0.0)
        for key in (
            "batch.protenixPocket",
            "batch.protenixContactMin",
            "batch.protenixContactMax",
            "batch.protenixContactAtomMin",
            "batch.protenixContactAtomMax",
        ):
            self.assertNotIn(key, entries)

    def test_asymmetric_pocket_protein(self):
        job = _base_job(
            [
                {"protein": {"id": "A", "sequence": "AGST", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
                {"protein": {"id": "B", "sequence": "GA", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            ],
            constraints=[
                {"pocket": {"binder": "B", "contacts": [["A", 2], ["A", 4]], "maxDistance": 8.0}},
            ],
        )
        entries, meta = self.export(job)
        self.assertEqual(meta["template.passes"], 0.0)
        n = 6
        pocket = entries["batch.protenixPocket"]
        self.assertEqual(len(pocket), n * n)
        expected = [0.0] * (n * n)
        for b in (4, 5):
            for p in (1, 3):
                expected[b * n + p] = 8.0
        self.assertEqual(pocket, tuple(expected))
        for b in (4, 5):
            for p in (1, 3):
                self.assertEqual(pocket[p * n + b], 0.0)
        self.assertNotIn("batch.protenixContactMax", entries)
        self.assertNotIn("batch.protenixContactAtomMax", entries)

    def test_symmetric_protein_token_contact(self):
        for min_dist in (None, 0.0):
            with self.subTest(min_dist=min_dist):
                contact = {"token1": ["A", 2], "token2": ["B", 1], "maxDistance": 6.0}
                if min_dist is not None:
                    contact["minDistance"] = min_dist
                job = _base_job(
                    [
                        {"protein": {"id": "A", "sequence": "AGST", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
                        {"protein": {"id": "B", "sequence": "GA", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
                    ],
                    constraints=[{"contact": contact}],
                )
                entries, _ = self.export(job)
                n = 6
                cmax = entries["batch.protenixContactMax"]
                cmin = entries["batch.protenixContactMin"]
                expected = [0.0] * (n * n)
                expected[1 * n + 4] = expected[4 * n + 1] = 6.0
                self.assertEqual(cmax, tuple(expected))
                self.assertEqual(cmin, tuple([0.0] * (n * n)))
                self.assertNotIn("batch.protenixPocket", entries)
                self.assertNotIn("batch.protenixContactAtomMax", entries)

    def test_protein_plus_smiles_ligand_pocket_and_contact(self):
        job = _base_job(
            [
                {"protein": {"id": "A", "sequence": "AGST", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
                {"ligand": {"id": "B", "smiles": "CCO"}},
            ],
            constraints=[
                {"pocket": {"binder": "B", "contacts": [["A", 1], ["A", 3]], "maxDistance": 7.5}},
                {"contact": {"token1": ["A", 2], "token2": ["B", 1, "O1"], "maxDistance": 5.5}},
            ],
        )
        entries, _ = self.export(job)
        # 4 protein tokens (0..3) + 3 heavy-atom ligand tokens for CCO (4..6; O1 is token 6)
        n = int(len(entries["batch.asymId"]))
        self.assertEqual(n, 7)
        pocket = entries["batch.protenixPocket"]
        exp_pocket = [0.0] * (n * n)
        for b in (4, 5, 6):
            for p in (0, 2):
                exp_pocket[b * n + p] = 7.5
        self.assertEqual(pocket, tuple(exp_pocket))

        cmax = entries["batch.protenixContactMax"]
        cmin = entries["batch.protenixContactMin"]
        # Find ligand token index for O1 (third atom of CCO -> token 6)
        lig_o = 6
        exp_cmax = [0.0] * (n * n)
        exp_cmax[1 * n + lig_o] = exp_cmax[lig_o * n + 1] = 5.5
        self.assertEqual(cmax, tuple(exp_cmax))
        self.assertEqual(cmin, tuple([0.0] * (n * n)))
        self.assertNotIn("batch.protenixContactAtomMax", entries)

    def test_ligand_atom_contact_with_min_distance(self):
        job = _base_job(
            [
                {"protein": {"id": "A", "sequence": "AG", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
                {"ligand": {"id": "B", "smiles": "CCO"}},
                {"ligand": {"id": "C", "smiles": "CCN"}},
            ],
            constraints=[
                {"contact": {"token1": ["B", 1, "O1"], "token2": ["C", 1, "N1"], "minDistance": 2.5, "maxDistance": 6.0}},
            ],
        )
        entries, _ = self.export(job)
        n = int(len(entries["batch.asymId"]))
        # AG (0..1) + CCO -> C1(2), C2(3), O1(4) + CCN -> C1(5), C2(6), N1(7)
        self.assertEqual(n, 8)
        amin = entries["batch.protenixContactAtomMin"]
        amax = entries["batch.protenixContactAtomMax"]
        exp_min = [0.0] * (n * n)
        exp_max = [0.0] * (n * n)
        exp_min[4 * n + 7] = exp_min[7 * n + 4] = 2.5
        exp_max[4 * n + 7] = exp_max[7 * n + 4] = 6.0
        self.assertEqual(amin, tuple(exp_min))
        self.assertEqual(amax, tuple(exp_max))
        self.assertNotIn("batch.protenixContactMax", entries)

    def test_atomized_modified_polymer_atom_contact_allowed(self):
        job = _base_job(
            [
                {
                    "protein": {
                        "id": "A",
                        "sequence": "AG",
                        "unpairedMsa": "",
                        "pairedMsa": "",
                        "templates": [],
                        "modifications": [{"ptmType": "MOD", "ptmPosition": 1}],
                    }
                },
                {"ligand": {"id": "B", "smiles": "CCO"}},
            ],
            constraints=[
                {"contact": {"token1": ["A", 1, "OG"], "token2": ["B", 1, "O1"], "minDistance": 1.8, "maxDistance": 4.5}},
            ],
        )
        job["userCCD"] = """data_MOD
_chem_comp.id MOD
_chem_comp.type 'L-PEPTIDE LINKING'
_chem_comp.mon_nstd_parent_comp_id SER
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
MOD N N 0 N 0.0 0.0 0.0
MOD CA C 0 N 1.4 0.0 0.0
MOD C C 0 N 2.4 1.0 0.0
MOD O O 0 N 2.4 2.2 0.0
MOD CB C 0 N 1.4 -1.0 1.0
MOD OG O 0 N 2.4 -1.8 1.0
#
"""
        entries, _ = self.export(job)
        n = int(len(entries["batch.asymId"]))
        # MOD atomized into 6 tokens (0..5; OG at 5) + GLY (6) + CCO (7..9; O1 at 9)
        self.assertEqual(n, 10)
        amax = entries["batch.protenixContactAtomMax"]
        amin = entries["batch.protenixContactAtomMin"]
        self.assertEqual(amax[5 * n + 9], 4.5)
        self.assertEqual(amax[9 * n + 5], 4.5)
        self.assertAlmostEqual(amin[5 * n + 9], 1.8, places=5)
        self.assertAlmostEqual(amin[9 * n + 5], 1.8, places=5)

    def test_refusals(self):
        two_proteins = [
            {"protein": {"id": "A", "sequence": "AGST", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            {"protein": {"id": "B", "sequence": "GA", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
        ]
        prot_and_lig = [
            {"protein": {"id": "A", "sequence": "AGST", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            {"ligand": {"id": "B", "smiles": "CCO"}},
        ]
        # 1. Polymer atom-level contact (both sides naming atoms on standard polymer residues)
        self.export(
            _base_job(two_proteins, [{"contact": {"token1": ["A", 1, "CA"], "token2": ["B", 1, "CA"], "maxDistance": 6.0}}]),
            error="multi-atom standard polymer residue",
        )
        # 2. Single-sided atom name on a standard polymer residue (in pocket and in contact)
        self.export(
            _base_job(two_proteins, [{"pocket": {"binder": "B", "contacts": [["A", 1, "CA"]], "maxDistance": 8.0}}]),
            error="standard polymer residues are residue-level tokens; omit the atom name",
        )
        self.export(
            _base_job(two_proteins, [{"contact": {"token1": ["A", 1, "CA"], "token2": ["B", 1], "maxDistance": 6.0}}]),
            error="standard polymer residues are residue-level tokens; omit the atom name",
        )
        self.export(
            _base_job(prot_and_lig, [{"contact": {"token1": ["A", 1, "CA"], "token2": ["B", 1, "O1"], "maxDistance": 6.0}}]),
            error="multi-atom standard polymer residue",
        )
        self.export(
            _base_job(prot_and_lig, [{"contact": {"token1": ["A", 1], "token2": ["B", 1], "maxDistance": 6.0}}]),
            error="a ligand token is named by its atom",
        )
        # 3. minDistance > 0 on a token-level contact
        self.export(
            _base_job(two_proteins, [{"contact": {"token1": ["A", 1], "token2": ["B", 1], "minDistance": 2.0, "maxDistance": 6.0}}]),
            error="minDistance > 0 is not used by Protenix token-level contacts",
        )
        self.export(
            _base_job(prot_and_lig, [{"contact": {"token1": ["A", 1], "token2": ["B", 1, "O1"], "minDistance": 2.0, "maxDistance": 6.0}}]),
            error="minDistance > 0 is not used by Protenix token-level contacts",
        )
        # 4. Same-chain pocket & same-chain contact
        self.export(
            _base_job(two_proteins, [{"pocket": {"binder": "A", "contacts": [["A", 2]], "maxDistance": 8.0}}]),
            error="pocket residue cannot be on the same chain as binder",
        )
        self.export(
            _base_job(two_proteins, [{"contact": {"token1": ["A", 1], "token2": ["A", 2], "maxDistance": 6.0}}]),
            error="contact pair cannot be on the same chain",
        )
        # 5. minDistance > 0 on boltz2
        self.export(
            _base_job(two_proteins, [{"contact": {"token1": ["A", 1], "token2": ["B", 1], "minDistance": 2.0, "maxDistance": 6.0}}]),
            family="boltz2",
            error="minDistance is supported by protenix05_constraint only",
        )
        # 6. Template refusals
        plain_job = _base_job([
            {"protein": {"id": "A", "sequence": "AGST", "unpairedMsa": "", "pairedMsa": "", "templates": []}},
        ])
        self.export(plain_job, flags=["--search-templates"], error="has no template embedder")
        tpl_cif = self.root / "tpl.cif"
        tpl_cif.write_text(CIF)
        self.export(plain_job, flags=[f"--template={tpl_cif}:X"], error="has no template embedder")
        self.export(plain_job, flags=["--template-slots=4"], error="has no template embedder")
        templated_job = _base_job([
            {
                "protein": {
                    "id": "A",
                    "sequence": "AG",
                    "unpairedMsa": "",
                    "pairedMsa": "",
                    "templates": [{"mmcif": CIF, "queryIndices": [0, 1], "templateIndices": [0, 1]}],
                }
            },
        ])
        self.export(templated_job, error="has no template embedder")

    def test_pocket_rejects_distance_range(self):
        gxx = shutil.which("g++")
        if not gxx:
            self.skipTest("g++ not available")
        src = self.root / "range_test.cpp"
        exe = self.root / "range_test"
        src.write_text(
            '#include "constraints.h"\n'
            '#include <cassert>\n'
            'int main() {\n'
            '  assert(!lf::constraintDistance("B: A2 @ 0..8").has_value());\n'
            '  assert(!lf::parsePocket("B: A2 @ 0..8").has_value());\n'
            '  assert(lf::parsePocket("B: A2 @ 8").has_value());\n'
            '  auto r = lf::parseContact("A2 - B3 @ 0..8");\n'
            '  assert(r && r->minDistance == 0.0 && r->maxDistance == 8.0);\n'
            '  return 0;\n'
            '}\n'
        )
        subprocess.run([gxx, "-std=c++17", f"-I{ROOT}", str(src), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
