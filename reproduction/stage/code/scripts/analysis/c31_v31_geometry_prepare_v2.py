#!/usr/bin/env python3
"""V31 geometry repair, additive: the original V31 scripts remain unchanged.

A missing C11 geometric stratum is supplemented using *coordinates only* from
V19. No eigenvalues, modes, PINN predictions, or scores are consulted.
Requires that no V31 geometry/outputs have previously been committed.
"""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import c31_v31_final as v1


def coords(rows, branch):
    return np.array(
        [[float(r['Mach']), float(r['alpha'])] for r in rows if r['branch'] == branch],
        dtype=np.float64
    ).reshape(-1, 2)


def main():
    v1.preflight()
    if v1.BASE.exists():
        raise RuntimeError(f'STOP: V31 output directory already exists: {v1.BASE}')
    index = v1.readcsv(v1.INDEX)
    if not index or not {'branch', 'Mach', 'alpha'}.issubset(index[0]):
        raise RuntimeError('C11 coordinate-index format invalid')
    prior = {}
    c11 = {}
    supports = {}
    print('========== V31 GEOMETRY SUPPORT AUDIT ==========')
    for branch in 'AB':
        test_rows = v1.readcsv(v1.V19 / f'TEST_{branch}_2000.csv')
        if len(test_rows) != 2000:
            raise RuntimeError(f'Invalid V19 {branch} geometry')
        prior[branch] = np.asarray(
            [[float(r['Mach']), float(r['alpha'])] for r in test_rows], dtype=float
        )
        c11[branch] = coords(index, branch)
        if len(c11[branch]) <= 500:
            raise RuntimeError(f'Insufficient C11 source {branch}: {len(c11[branch])}')
        supports[branch] = {}
        for region in v1.REGIONS:
            p1 = c11[branch][[v1.select_region(x) == region for x in c11[branch]]]
            p2 = prior[branch][[v1.select_region(x) == region for x in prior[branch]]]
            # C11 is preferred if it offers meaningful support, otherwise geometry-only V19.
            if len(p1) >= 50:
                source, selected = p1, 'C11_GEOMETRY'
            elif len(p2) >= 50:
                source, selected = p2, 'V19_GEOMETRY_ONLY'
            else:
                raise RuntimeError(
                    f'Insufficient {branch}/{region} geometrical support: C11={len(p1)}, V19={len(p2)}. '
                    'No geometry committed; inspect before changing domain definitions.'
                )
            supports[branch][region] = (source, selected, len(p1), len(p2))
            print(f'{branch:1s} {region:11s} C11={len(p1):5d} V19={len(p2):5d} source={selected}')

    rng = np.random.default_rng(v1.RNG_SEED)
    bounds = {'A': (0., 1.9, 0.001, 1.998), 'B': (0., 1.49, 0.001, 0.998)}
    output = []
    for branch in 'AB':
        old_tree = cKDTree(c11[branch]); held_tree = cKDTree(prior[branch])
        used = set()
        lo_m, hi_m, lo_a, hi_a = bounds[branch]
        for region in v1.REGIONS:
            source, selected, n_c11, n_v19 = supports[branch][region]
            count = 0; attempts = 0
            while count < v1.N_PER_REGION:
                attempts += 1
                if attempts > 500000:
                    raise RuntimeError(f'Sampling exhausted at {branch}/{region}, no write performed')
                parent = source[int(rng.integers(len(source)))]
                scale = float(rng.uniform(.0015, .0065))
                angle = float(rng.uniform(0., 2*np.pi))
                m = float(parent[0] + scale*np.cos(angle))
                a = float(parent[1] + scale*np.sin(angle))
                if not(lo_m < m < hi_m and lo_a < a < hi_a):
                    continue
                if v1.select_region((m, a)) != region:
                    continue
                # Enforce disjoint coordinate sets from both sources.
                if old_tree.query((m, a))[0] < .0003 or held_tree.query((m, a))[0] < .0003:
                    continue
                key = (round(m, 10), round(a, 10))
                if key in used:
                    continue
                used.add(key)
                output.append({
                    'sample_id':len(output), 'branch':branch, 'region':region,
                    'Mach':f'{m:.10f}', 'alpha':f'{a:.10f}'
                })
                count += 1
            print(f'GENERATED {branch} {region}: {count} candidates in {attempts} draws')

    if len(output) != 4000:
        raise RuntimeError('Wrong total geometry count')
    # The original script never created BASE on failure, so create only now.
    v1.BASE.mkdir(parents=True, exist_ok=False)
    geometry = v1.BASE / 'GEOMETRY_V31_4000.csv'
    with geometry.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader();w.writerows(output)
    v1.jwrite_new(v1.BASE/'PRECOMMIT_V31.json', {
        'campaign':'C31_V31_FINAL_INDEPENDENT_V1',
        'geometry_revision':'GEOMETRY_PREPARE_V2_C11_GAP_REPAIR',
        'seed':v1.RNG_SEED,
        'n':4000,
        'per_branch':2000,
        'per_region_per_branch':v1.N_PER_REGION,
        'geometry_sha256':v1.hashfile(geometry),
        'C11_geometry_index_sha256':v1.hashfile(v1.INDEX),
        'V19_geometry_inputs_sha256':{
            b:v1.hashfile(v1.V19/f'TEST_{b}_2000.csv') for b in 'AB'
        },
        'baseline_checkpoint_sha256':v1.SHA,
        'support_by_branch_region':{
            b:{rg:dict(source=s[1],n_C11=s[2],n_V19=s[3])
               for rg,s in supports[b].items()} for b in 'AB'
        },
        'method':'C11 geometry perturbations with V19 GEOMETRY-ONLY support for sparse C11 strata; '
                 '0.0003 exclusion radius from C11 and V19; independent random seed; '
                 'no reference labels, PINN predictions, or model performance consulted',
        'final_test_intent':'Not for training, model selection, anchor tuning, or tuning thresholds',
        'classical_certification_policy':'Do not substitute points that fail certification; report all 4000',
        'limitations':'Fresh coordinates but stratified geometry is conditioned on prior C11/V19 coordinate support; '
                      'reference convergence and separate certification are still required.'
    })
    v1.check_geo()
    print('V31 GEOMETRY V2 PRECOMMITTED SUCCESSFULLY')


if __name__ == '__main__':
    main()
