"""Check selected invariants at every frame for seeds 0--49.
This is software verification, not a sensitivity analysis or biological validation."""
import argparse, csv, sys
from pathlib import Path
import numpy as np
import virtual_cell_revised as m

def audit(seed, frames=1000):
    m.initialize(seed)
    excursions=0; inward=0; min_r=float('inf'); max_r=0.0
    for f in range(1,frames+1):
        m.step(f)
        assert 0 <= m.atp_level <= 200, (seed,f,'ATP bound')
        assert 0 <= m.mapk_proxy <= 0.96, (seed,f,'proxy bound')
        assert 0 <= int(m.receptor_states.sum()) <= m.N_LIGANDS, (seed,f,'receptor count')
        assert m.vesicles_formed-m.vesicles_delivered==len(m.vesicles), (seed,f,'vesicle balance')
        assert int(m.active_ligands.sum()+m.receptor_states.sum()) + m.CLUSTER_SIZE*m.vesicles_formed == m.N_LIGANDS, (seed,f,'ligand accounting')
        r=np.hypot(m.x_lig[m.active_ligands],m.y_lig[m.active_ligands])
        if len(r):
            min_r=min(min_r,float(r.min())); max_r=max(max_r,float(r.max()))
            excursions+=int((r>18).sum()); inward+=int((r<10).sum())
    return dict(seed=seed,frames=frames,status='PASS',ATP_min=min(m.history_atp),ATP_max=max(m.history_atp),
      proxy_min_percent=min(m.history_mapk),proxy_max_percent=max(m.history_mapk),bound_receptors_last=m.history_receptors[-1],
      vesicles_formed=m.vesicles_formed,vesicles_delivered=m.vesicles_delivered,
      free_ligand_min_radius_um=min_r,free_ligand_max_radius_um=max_r,free_ligand_observations_r_gt_18=excursions,free_ligand_observations_r_lt_10=inward)

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path,default=Path('multiseed_verification.csv')); args=parser.parse_args()
    rows=[audit(seed) for seed in range(50)]
    with args.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('50/50 seeds passed all stated per-frame invariants; 50,000 frames.')
    print('Boundary audit (descriptive; not a pass criterion):')
    print('Free ligand radius range:',min(r['free_ligand_min_radius_um'] for r in rows),max(r['free_ligand_max_radius_um'] for r in rows))
    print('Runs showing r > 18:',sum(r['free_ligand_observations_r_gt_18']>0 for r in rows))
    print('Runs showing r < 10:',sum(r['free_ligand_observations_r_lt_10']>0 for r in rows))
    print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'Matplotlib:',m.plt.matplotlib.__version__)
if __name__=='__main__': main()
