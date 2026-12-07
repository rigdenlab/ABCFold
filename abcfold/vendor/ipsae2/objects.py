"""Named polymer selections and unions of original molecular tokens."""
from dataclasses import dataclass
import re
import numpy as np
from scipy.spatial import cKDTree
from .contacts import MoleculeGeometry, contact_units


@dataclass
class MolecularObject:
    chn: str
    mol: str
    type: str
    kind: str
    indices: np.ndarray
    chains: tuple
    selection: str
    name: str | None = None

    @property
    def key(self):
        return self.chn, self.mol


def extended_mode(regions=(), groups=()):
    # Keep the original disjoint whole-chain grouping behavior for legacy calls.
    return bool(regions or any('=' in g or ':' in g for g in groups or ()))


def _split_name(spec):
    if '=' not in spec:
        return spec, None
    selection, name = spec.split('=', 1)
    if not re.fullmatch(r'[A-Za-z0-9_.]+', name):
        raise ValueError(f'Invalid object name {name!r}; use letters, digits, underscores or dots')
    return selection, name


def build_objects(tokens, regions=(), groups=()):
    """Construct objects without modifying coordinates, numbering or the PAE array."""
    from .scores import TYPE_ORDER, molecule_label, resolve_groups
    first = tokens.drop_duplicates('chain')
    types = dict(zip(first.chain.astype(str), first.type.astype(str)))
    chains = list(types)
    chain_array = tokens.chain.astype(str).to_numpy()
    original = {c: MolecularObject(c, molecule_label(tokens, c, types[c]), types[c],
                    'chain', np.flatnonzero(chain_array == c), (c,), c, c) for c in chains}
    objects = [original[c] for c in sorted(chains, key=lambda c: TYPE_ORDER[types[c]])]
    keys = {o.key for o in objects}

    def append(o):
        if o.key in keys:
            raise ValueError(f'Duplicate molecular object {o.chn}:{o.mol}')
        if o.name in original:
            raise ValueError(f'Object name {o.name!r} conflicts with a full-chain ID')
        keys.add(o.key)
        objects.append(o)

    legacy = not extended_mode(regions, groups)
    if legacy:
        entities = resolve_groups(tokens, groups)
        for label, members in entities.items():
            if len(members) > 1:
                objects.append(MolecularObject(label, '+'.join(original[c].mol for c in members),
                    '+'.join(types[c] for c in members), 'group',
                    np.flatnonzero(np.isin(chain_array, members)), members, label, label))
        return objects

    for spec in regions or ():
        selection, name = _split_name(spec)
        if selection.count(':') != 1:
            raise ValueError(f'Invalid --region {spec!r}; use CHAINS:RANGES[=NAME]')
        chain_spec, ranges = selection.split(':')
        members = chain_spec.split(',')
        if len(set(members)) != len(members) or any(c not in original for c in members):
            raise ValueError(f'Unknown or repeated chain in --region {spec!r}; available: {", ".join(chains)}')
        wanted = set()
        for part in ranges.split('+'):
            m = re.fullmatch(r'([1-9][0-9]*)(?:-([1-9][0-9]*))?', part)
            if not m:
                raise ValueError(f'Invalid residue range {part!r} in --region {spec!r}')
            start, end = int(m[1]), int(m[2] or m[1])
            if end < start:
                raise ValueError(f'Reversed residue range {part!r}')
            # Compare against modeled positions before expanding an unbounded range.
            if end - start + 1 > len(tokens):
                raise ValueError(f'Residue range {part!r} exceeds modeled token count')
            wanted.update(range(start, end+1))
        for c in members:
            if types[c] not in ('prot', 'nuc'):
                raise ValueError(f'--region requires a polymer; chain {c} is {types[c]}')
            indices = original[c].indices
            positions = tokens.iloc[indices].resnum.astype(str).to_numpy()
            # PDB insertion codes are not silently interpreted as integers.
            for p in positions:
                match = re.fullmatch(r'([0-9]+)[A-Za-z]+', p)
                if match and int(match[1]) in wanted:
                    raise ValueError(f'Insertion-coded residue {c}:{p} is not supported by --region')
            selected = np.isin(positions, [str(x) for x in wanted])
            missing = wanted - {int(p) for p in positions[selected]}
            if missing:
                sample = ','.join(map(str, sorted(missing)[:10]))
                raise ValueError(f'--region {spec!r}: chain {c} missing modeled residue(s) {sample}')
            append(MolecularObject(c, name or ranges, types[c], 'region', indices[selected],
                                   (c,), f'{c}:{ranges}', name or ranges))

    def resolve(ref):
        if ref in original:
            return original[ref]
        if ':' in ref:
            c, n = ref.split(':', 1)
            matches = [o for o in objects if o.kind != 'chain' and o.chn == c and o.name == n]
        else:
            matches = [o for o in objects if o.kind != 'chain' and o.name == ref]
        if len(matches) != 1:
            raise ValueError(f'{"Ambiguous" if matches else "Unknown"} --group member {ref!r}; '
                             'use CHAIN:NAME for ambiguous names; define groups before referring to them')
        return matches[0]

    for spec in groups or ():
        selection, name = _split_name(spec)
        refs = selection.split('+')
        if len(refs) < 2 or any(not r for r in refs) or len(set(refs)) != len(refs):
            raise ValueError(f'Invalid --group {spec!r}; use two or more distinct objects joined by +')
        members = [resolve(r) for r in refs]
        if len({o.key for o in members}) != len(members):
            raise ValueError(f'Invalid --group {spec!r}: repeated molecular object')
        # Order chains as supplied, retain canonical PAE token order for tie breaking.
        cs = tuple(dict.fromkeys(c for o in members for c in o.chains))
        idx = np.unique(np.concatenate([o.indices for o in members]))
        default = '+'.join(o.mol for o in members)
        append(MolecularObject('+'.join(cs), name or default, '+'.join(types[c] for c in cs),
                               'group', idx, cs, selection, name or selection))
    return objects


def object_pairs(objects):
    """All disjoint pairs involving a region/group, groups first for legacy direction."""
    from .scores import TYPE_ORDER
    groups = [o for o in objects if o.kind == 'group']
    others = sorted((o for o in objects if o.kind != 'group'), key=lambda o: TYPE_ORDER[o.type])
    ordered = groups + others
    for i, a in enumerate(ordered):
        for b in ordered[i+1:]:
            if a.kind == b.kind == 'chain':
                continue
            if np.intersect1d(a.indices, b.indices, assume_unique=True).size:
                continue
            yield a, b


class ObjectContacts:
    """Cache heavy-atom geometry per selected object, including intrachain subsets."""
    def __init__(self, tokens, geometries):
        self.tokens = tokens
        self.geometries = geometries
        self.cache = {}

    def geometry(self, obj):
        if obj.key not in self.cache:
            if obj.kind == 'chain':
                self.cache[obj.key] = self.geometries[obj.chn]
            else:
                keys = set(self.tokens.iloc[obj.indices].unit_key)
                xyz, units = [], []
                for c in obj.chains:
                    g = self.geometries[c]
                    keep = np.isin(g.unit_ids, list(keys))
                    xyz.append(g.xyz[keep]); units.append(g.unit_ids[keep])
                x, u = np.concatenate(xyz), np.concatenate(units)
                self.cache[obj.key] = (MoleculeGeometry(x, u, x.min(0), x.max(0), cKDTree(x))
                                       if len(x) else None)
        return self.cache[obj.key]

    def contacts(self, a, b, cutoff):
        ga, gb = self.geometry(a), self.geometry(b)
        return contact_units(ga, gb, cutoff) if ga is not None and gb is not None else (set(), set())


def object_table(objects, tokens):
    import pandas as pd
    return pd.DataFrame([dict(chn=o.chn, mol=o.mol, type=o.type, kind=o.kind,
        n_tokens=len(o.indices), n_units=tokens.iloc[o.indices].unit_key.nunique(),
        selection=o.selection, token_ids=','.join(map(str, tokens.iloc[o.indices].token_id)))
        for o in objects])
