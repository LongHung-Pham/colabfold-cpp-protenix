#!/usr/bin/env python3
"""Hold featurise/dialects.inc - every AF3-lineage family's conventions - to af3-any-model's model_config.py.

    python featurise/check_dialects.py <colabfold-jax checkout>     # with a python that imports its alphafold3
                                                                    # (3.11+: base_config.py wants dataclass_transform)

dialects.inc is maintained here by hand: most of its rows are port conventions no reference tuple names. But where a
row is the camelCase of one of model_config.py's uppercase family tuples (perAtomHeadsByRank: PER_ATOM_HEADS_BY_RANK),
the reference is the source, and the row must say true for exactly the families the tuple lists. The tuples are read
by IMPORTING model_config.py, never by a regex over it: several are built from other tuples or from expressions.

A family can reach the same behaviour through a branch gated on its own name rather than through the tuple - chai-1
has its own primitives throughout. Those cells are EXCEPTIONS below, each with the reference line that says so; a
disagreement not listed fails. Exits 1 on any failure.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# (row, family): where in the reference that family reaches the behaviour without being in the tuple
EXCEPTIONS = {
    ("distogramBias", "chai1"): "network/distogram_head.py: `if self.global_config.model == 'chai1'` - its own head, with a bias",
    ("perBlockPairLayerNorm", "chai1"): "network/diffusion_transformer.py: `chai = self.global_config.model == 'chai1'` - its own per-block norm",
    ("preSymmetrisedPde", "boltz2"): "model_config.py: 'boltz2 symmetrises first and then splits by chain' - the pair symmetrised before its head",
}
# the rows this check must find matched, or a renamed row or tuple would make it pass by checking nothing
MIN_MATCHED = 16


def camel(name):
    words = name.lower().split("_")
    return words[0] + "".join(w.capitalize() for w in words[1:])


def matrix(path):
    text = open(path).read()
    fams = re.search(r"dialectFamilies\(\) \{\s*static const std::vector<const char\*> f = \{([^}]*)\}", text)
    if not fams:
        sys.exit(f"{path}: no dialectFamilies()")
    families = re.findall(r'"([^"]+)"', fams.group(1))
    rows = {m.group(1): re.findall(r'"([^"]*)"', m.group(2))
            for m in re.finditer(r'^\s*\{"([^"]+)",\s*\{((?:"[^"]*",?\s*)+)\}\}', text, re.M)}
    for key, cells in rows.items():
        if len(cells) != len(families):
            sys.exit(f"{path}: row {key} has {len(cells)} cells for {len(families)} families")
    return families, rows


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.path.insert(0, os.path.join(sys.argv[1], "src"))
    from alphafold3.model import model_config
    families, rows = matrix(os.path.join(HERE, "dialects.inc"))
    tuples = {k: v for k, v in vars(model_config).items()
              if k.isupper() and isinstance(v, tuple) and v and all(isinstance(x, str) for x in v)}
    matched, failures, used = 0, [], set()
    for name, members in sorted(tuples.items()):
        key = camel(name)
        if key not in rows:
            continue
        matched += 1
        for family, cell in zip(families, rows[key]):
            stated = cell not in ("false", "null", "")
            if stated == (family in members):
                continue
            if (key, family) in EXCEPTIONS:
                used.add((key, family))
                continue
            failures.append(f"{key} ({name}): {family} is {cell or 'unset'} here, "
                            f"{'in' if family in members else 'not in'} the tuple")
    for stale in sorted(set(EXCEPTIONS) - used):
        failures.append(f"exception {stale} no longer needed: the row and the tuple agree - delete it")
    if matched < MIN_MATCHED:
        failures.append(f"only {matched} rows matched a model_config.py tuple (expected at least {MIN_MATCHED})")
    for f in failures:
        print("FAIL", f)
    print(f"{matched} rows held to model_config.py over {len(families)} families, {len(used)} named exceptions, "
          f"{len(failures)} failures")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
