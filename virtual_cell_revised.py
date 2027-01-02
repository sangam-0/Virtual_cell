"""Revised illustrative virtual-cell simulation; not a predictive biological model."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import argparse
import csv
import copy
import sys
from pathlib import Path
from matplotlib.collections import LineCollection

# ==========================================
# 1. ILLUSTRATIVE SIMULATION PARAMETERS
# ==========================================
CELL_RADIUS = 10.0
N_MEMBRANE_SLOTS = 150

LIPID_RATIO = 0.50
CHANNEL_RATIO = 0.10
PUMP_RATIO = 0.10
RECEPTOR_RATIO = 0.30

N_LIGANDS = 40
LIGAND_SPEED = 0.12

CLUSTER_SIZE = 3
CLUSTER_ANGLE_SPAN = 0.35

N_MICROTUBULES = 12
MOTOR_SPEED = 0.08
CAPTURE_RADIUS = 1.5

INITIAL_ATP = 100
MAX_ATP = 200
N_MITOCHONDRIA = 5
ATP_PRODUCTION_RATE = 0.5
ATP_COST_MOTOR = 0.2

MAX_SECOND_MESSENGER = 100.0
SIGNAL_DECAY = 0.04

TRANSCRIPTION_TIME = 50
TRANSLATION_TIME = 80
GENE_INIT_PROB = 0.25
SIGNAL_THRESHOLD = 0.5

TIME_STEPS = 1000
RANDOM_SEED = 42

# ==========================================
# 2. INITIALIZE SYSTEMS
# ==========================================
def generate_solutes(count, min_r, max_r):
    r = np.sqrt(np.random.rand(count)) * (max_r - min_r) + min_r
    theta = 2 * np.pi * np.random.rand(count)
    return r * np.cos(theta), r * np.sin(theta)

def initialize(seed=RANDOM_SEED):
    global angles, membrane_types, x_lipid_out, y_lipid_out, x_lipid_in, y_lipid_in
    global x_mem, y_mem, receptor_states, bound_ligand_map, active_membrane_slots, microtubules
    global x_lig, y_lig, vx_lig, vy_lig, active_ligands, vesicles
    global vesicles_delivered, vesicles_formed, lysosomes, atp_level, mitochondria, second_messenger_level
    global mapk_proxy, nucleus, gene_queue, protein_inventory, history_time, history_atp
    global history_mapk, history_receptors, history_delivered, history_formed
    np.random.seed(seed)
    angles = np.linspace(0, 2 * np.pi, N_MEMBRANE_SLOTS, endpoint=False)
    membrane_types = np.zeros(N_MEMBRANE_SLOTS, dtype=int)
    n_channels = int(N_MEMBRANE_SLOTS * CHANNEL_RATIO)
    n_pumps = int(N_MEMBRANE_SLOTS * PUMP_RATIO)
    n_receptors = int(N_MEMBRANE_SLOTS * RECEPTOR_RATIO)

    all_indices = np.arange(N_MEMBRANE_SLOTS)
    np.random.shuffle(all_indices)
    membrane_types[all_indices[:n_channels]] = 1
    membrane_types[all_indices[n_channels:n_channels+n_pumps]] = 2
    membrane_types[all_indices[n_channels+n_pumps:n_channels+n_pumps+n_receptors]] = 3

    x_lipid_out = (CELL_RADIUS + 0.3) * np.cos(angles)
    y_lipid_out = (CELL_RADIUS + 0.3) * np.sin(angles)
    x_lipid_in = (CELL_RADIUS - 0.3) * np.cos(angles)
    y_lipid_in = (CELL_RADIUS - 0.3) * np.sin(angles)
    x_mem = CELL_RADIUS * np.cos(angles)
    y_mem = CELL_RADIUS * np.sin(angles)

    receptor_states = np.zeros(N_MEMBRANE_SLOTS, dtype=int)
    bound_ligand_map = {i: -1 for i in range(N_MEMBRANE_SLOTS)}
    active_membrane_slots = np.ones(N_MEMBRANE_SLOTS, dtype=bool)

    microtubule_angles = np.linspace(0, 2 * np.pi, N_MICROTUBULES, endpoint=False)
    microtubules = [{'angle': ang, 'x_start': 0, 'y_start': 0,
                    'x_end': (CELL_RADIUS - 1.0) * np.cos(ang),
                    'y_end': (CELL_RADIUS - 1.0) * np.sin(ang)} for ang in microtubule_angles]


    x_lig, y_lig = generate_solutes(N_LIGANDS, CELL_RADIUS + 1.5, CELL_RADIUS + 8.0)
    vx_lig = np.random.normal(0, LIGAND_SPEED, N_LIGANDS)
    vy_lig = np.random.normal(0, LIGAND_SPEED, N_LIGANDS)
    active_ligands = np.ones(N_LIGANDS, dtype=bool)

    vesicles = []
    vesicles_delivered = 0
    lysosomes = [{'x': 1.5 * np.cos(i * 2 * np.pi / 3), 'y': 1.5 * np.sin(i * 2 * np.pi / 3), 'radius': 1.2, 'contents': 0} for i in range(3)]

    atp_level = INITIAL_ATP
    mitochondria = [{'x': (3 + np.random.rand() * 4) * np.cos(i), 'y': (3 + np.random.rand() * 4) * np.sin(i), 'activity': 1.0} for i in np.linspace(0, 2*np.pi, N_MITOCHONDRIA, endpoint=False)]

    second_messenger_level = 0.0
    mapk_proxy = 0.0

    nucleus = {'x': 0, 'y': 0, 'radius': 2.0}
    gene_queue = []
    protein_inventory = {'receptor': 0, 'cargo': 0}

    history_time = []
    history_delivered = []
    history_formed = []
    vesicles_formed = 0
    history_atp = []
    history_mapk = []
    history_receptors = []

# ==========================================
# 3. COMPUTATIONAL UPDATE FUNCTIONS
# ==========================================
def produce_atp():
    global atp_level
    atp_previous = atp_level
    demand_factor = max(0.2, 1.0 - atp_previous / MAX_ATP)
    total_production = sum(
        ATP_PRODUCTION_RATE * m['activity'] * demand_factor
        for m in mitochondria
    )
    for mito in mitochondria:
        mito['activity'] = 0.5 + 0.5 * demand_factor
    atp_level = min(MAX_ATP, atp_previous + total_production)


def consume_atp(amount):
    global atp_level
    if atp_level >= amount:
        atp_level -= amount
        return True
    return False

def process_signaling():
    global second_messenger_level, mapk_proxy
    bound_count = np.sum(receptor_states == 1)
    signal_input = bound_count * 3.0
    second_messenger_level = min(MAX_SECOND_MESSENGER, second_messenger_level + signal_input)
    second_messenger_level = max(0.0, second_messenger_level - SIGNAL_DECAY * MAX_SECOND_MESSENGER)
    mapk_proxy = second_messenger_level / MAX_SECOND_MESSENGER

    if mapk_proxy > SIGNAL_THRESHOLD and np.random.rand() < GENE_INIT_PROB:
        gene_queue.append({'type': np.random.choice(['receptor', 'cargo']), 'stage': 'transcribing', 'timer': TRANSCRIPTION_TIME})

def process_gene_expression():
    for gene in gene_queue[:]:
        gene['timer'] -= 1
        if gene['timer'] <= 0:
            if gene['stage'] == 'transcribing':
                gene['stage'] = 'translating'
                gene['timer'] = TRANSLATION_TIME
            elif gene['stage'] == 'translating':
                protein_inventory[gene['type']] += 1
                gene_queue.remove(gene)

def replenish_membrane_proteins():
    global active_membrane_slots
    if protein_inventory['receptor'] > 0:
        empty_slots = np.where(~active_membrane_slots & (membrane_types == 3))[0]
        if len(empty_slots) > 0:
            active_membrane_slots[empty_slots[0]] = True
            protein_inventory['receptor'] -= 1

def membrane_index(theta):
    normalized = theta % (2 * np.pi)
    return int(np.round(normalized / (2 * np.pi) * N_MEMBRANE_SLOTS)) % N_MEMBRANE_SLOTS


def circular_mean(cluster_angles):
    return np.arctan2(
        np.mean(np.sin(cluster_angles)), np.mean(np.cos(cluster_angles))
    ) % (2 * np.pi)


def check_binding():
    for i in range(N_LIGANDS):
        if not active_ligands[i]: continue
        r = np.sqrt(x_lig[i]**2 + y_lig[i]**2)
        if CELL_RADIUS - 0.8 < r < CELL_RADIUS + 0.8:
            theta = np.arctan2(y_lig[i], x_lig[i])
            idx = membrane_index(theta)
            if membrane_types[idx] == 3 and receptor_states[idx] == 0 and active_membrane_slots[idx]:
                receptor_states[idx] = 1
                bound_ligand_map[idx] = i
                active_ligands[i] = False
                x_lig[i] = x_mem[idx]
                y_lig[i] = y_mem[idx]

def check_endocytosis():
    bound_indices = np.where((receptor_states == 1) & active_membrane_slots)[0]
    if len(bound_indices) >= CLUSTER_SIZE:
        bound_angles = np.sort(angles[bound_indices])
        for i in range(len(bound_angles)):
            span = (bound_angles[(i + CLUSTER_SIZE - 1) % len(bound_angles)] - bound_angles[i]) % (2 * np.pi)
            if span < CLUSTER_ANGLE_SPAN:
                cluster_angles = [bound_angles[(i + j) % len(bound_angles)] for j in range(CLUSTER_SIZE)]
                trigger_vesicle_formation(cluster_angles)
                return

def trigger_vesicle_formation(cluster_angles):
    cluster_indices = [np.where(np.isclose(angles, ang, atol=0.01))[0][0] for ang in cluster_angles]
    global vesicles_formed
    mean_theta = circular_mean(cluster_angles)
    vesicles_formed += 1
    vesicle_cx = (CELL_RADIUS - 2.0) * np.cos(mean_theta)
    vesicle_cy = (CELL_RADIUS - 2.0) * np.sin(mean_theta)

    v_lig_x, v_lig_y = [], []
    for idx in cluster_indices:
        lig_idx = bound_ligand_map[idx]
        if lig_idx != -1:
            v_lig_x.append(x_lig[lig_idx] - vesicle_cx)
            v_lig_y.append(y_lig[lig_idx] - vesicle_cy)
            active_ligands[lig_idx] = False
            x_lig[lig_idx], y_lig[lig_idx] = 999, 999
        active_membrane_slots[idx] = False
        receptor_states[idx] = 0
        bound_ligand_map[idx] = -1

    vesicle_angles = np.linspace(0, 2 * np.pi, 20)
    vesicles.append({
        'cx': vesicle_cx, 'cy': vesicle_cy, 'vx': 0, 'vy': 0,
        'lipids_x': 1.2 * np.cos(vesicle_angles),
        'lipids_y': 1.2 * np.sin(vesicle_angles),
        'contents_x': np.array(v_lig_x), 'contents_y': np.array(v_lig_y),
        'captured': False
    })

def transport_vesicles():
    global vesicles_delivered
    for v in vesicles[:]:
        if v['captured']:
            if not consume_atp(ATP_COST_MOTOR): continue
            v['cx'] += v['vx']
            v['cy'] += v['vy']
            for lyso in lysosomes:
                if np.sqrt((v['cx'] - lyso['x'])**2 + (v['cy'] - lyso['y'])**2) < lyso['radius'] + 1.2:
                    lyso['contents'] += 1
                    vesicles_delivered += 1
                    vesicles.remove(v)
                    break
        else:
            v_angle = np.arctan2(v['cy'], v['cx'])
            closest_mt = microtubules[np.argmin([np.abs((v_angle - mt['angle'] + np.pi) % (2 * np.pi) - np.pi) for mt in microtubules])]
            dist_to_mt = np.sqrt((v['cx'] - (v['cx']*np.cos(closest_mt['angle']) + v['cy']*np.sin(closest_mt['angle']))*np.cos(closest_mt['angle']))**2 +
                                 (v['cy'] - (v['cx']*np.cos(closest_mt['angle']) + v['cy']*np.sin(closest_mt['angle']))*np.sin(closest_mt['angle']))**2)
            if dist_to_mt < CAPTURE_RADIUS and np.sqrt(v['cx']**2 + v['cy']**2) > 3.0:
                v['captured'] = True
                v['vx'] = -np.cos(closest_mt['angle']) * MOTOR_SPEED
                v['vy'] = -np.sin(closest_mt['angle']) * MOTOR_SPEED

def step(frame):
    global x_lig, y_lig, vx_lig, vy_lig

    produce_atp()
    process_gene_expression()
    process_signaling()
    replenish_membrane_proteins()

    for i in range(N_LIGANDS):
        if active_ligands[i]:
            x_lig[i] += vx_lig[i]
            y_lig[i] += vy_lig[i]
            r = np.sqrt(x_lig[i]**2 + y_lig[i]**2)
            if r > CELL_RADIUS + 8.0 or r < CELL_RADIUS + 0.8:
                vx_lig[i] *= -1; vy_lig[i] *= -1
                vx_lig[i] += np.random.normal(0, 0.02)
                vy_lig[i] += np.random.normal(0, 0.02)

    check_binding()
    check_endocytosis()
    transport_vesicles()


    history_time.append(frame)
    history_atp.append(atp_level)
    history_mapk.append(mapk_proxy * 100)
    history_receptors.append(int(np.sum(receptor_states == 1)))
    history_delivered.append(vesicles_delivered)
    history_formed.append(vesicles_formed)


def snapshot():
    return copy.deepcopy(dict(
        x=x_lig[active_ligands], y=y_lig[active_ligands],
        active=active_membrane_slots, receptors=receptor_states,
        vesicles=vesicles, atp=atp_level, proxy=mapk_proxy,
        genes=len(gene_queue), inventory=protein_inventory,
        delivered=vesicles_delivered, formed=vesicles_formed))


def simulate(seed=RANDOM_SEED, frames=TIME_STEPS, snapshot_frame=330,
             record_all=False):
    if not 1 <= snapshot_frame <= frames:
        raise ValueError("snapshot_frame must be in 1..frames")
    initialize(seed)
    states = {}
    for frame in range(1, frames + 1):
        step(frame)
        if record_all or frame == snapshot_frame:
            states[frame] = snapshot()
    return states


def save_history(path):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'ATP_au', 'MAPK_associated_proxy_percent',
                         'bound_receptors', 'vesicles_formed', 'vesicles_delivered'])
        writer.writerows(zip(history_time, history_atp, history_mapk,
                             history_receptors, history_formed, history_delivered))


def make_dashboard(states, frame, seed, output, animate=False):
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 15,
                         'axes.labelsize': 13, 'xtick.labelsize': 12,
                         'ytick.labelsize': 12})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6),
                                   gridspec_kw={'width_ratios': [1, 1.05]})
    ax1.set(xlim=(-19, 19), ylim=(-19, 19), aspect='equal',
            title='A. Spatial cell abstraction')
    ax1.set_xlabel('x (μm)')
    ax1.set_ylabel('y (μm)')
    nucleus_plot = plt.Circle((0, 0), nucleus['radius'], color='darkblue', alpha=0.6)
    ax1.add_patch(nucleus_plot)
    ax1.scatter([m['x'] for m in mitochondria], [m['y'] for m in mitochondria],
                c='red', s=55, edgecolors='darkred', label='Mitochondria')
    ax1.add_collection(LineCollection(
        [[(mt['x_start'], mt['y_start']), (mt['x_end'], mt['y_end'])]
         for mt in microtubules], colors='gray', linewidths=0.8, alpha=0.55))
    ax1.scatter([l['x'] for l in lysosomes], [l['y'] for l in lysosomes],
                c='gold', s=70, edgecolors='orange', marker='s')
    ax1.scatter(np.concatenate([x_lipid_out, x_lipid_in]),
                np.concatenate([y_lipid_out, y_lipid_in]), c='cyan', s=3)
    mem_plot = ax1.scatter(x_mem, y_mem, s=18, edgecolors='black', linewidths=0.2)
    lig_plot = ax1.scatter([], [], c='magenta', s=12, zorder=5)
    status = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, va='top',
                      fontsize=11, bbox=dict(facecolor='white', alpha=0.85))
    ax2.set(xlim=(0, len(history_time) if animate else frame), ylim=(0, 210),
            title='B. Computational state trajectories',
            xlabel='Simulation frame', ylabel='ATP (a.u.) / proxy (%)')
    ax2.grid(alpha=0.2)
    ax3 = ax2.twinx()
    ax3.set(ylim=(0, N_LIGANDS), ylabel='Bound receptor count')
    line_atp, = ax2.plot([], [], color='crimson', label='ATP (a.u.)')
    line_proxy, = ax2.plot([], [], color='purple', label='MAPK-associated proxy (%)')
    line_receptors, = ax3.plot([], [], color='darkorange', label='Bound receptors')
    ax2.legend(handles=[line_atp, line_proxy, line_receptors],
               loc='upper left', fontsize=11)
    vesicle_artists = []

    def draw(f):
        state = states[f]
        lig_plot.set_offsets(np.c_[state['x'], state['y']])
        colors = []
        for i, t in enumerate(membrane_types):
            if not state['active'][i]:
                colors.append('white')
            elif t == 0:
                colors.append('cyan')
            elif t == 1:
                colors.append('green')
            elif t == 2:
                colors.append('blue')
            else:
                colors.append('darkred' if state['receptors'][i] == 1 else 'red')
        mem_plot.set_color(colors)
        for artist in vesicle_artists:
            artist.remove()
        vesicle_artists.clear()
        for v in state['vesicles']:
            vesicle_artists.append(ax1.scatter(
                v['lipids_x'] + v['cx'], v['lipids_y'] + v['cy'],
                c='orange' if v['captured'] else 'cyan', s=9, edgecolors='black',
                linewidths=0.2))
            # Scale cargo marker offsets for schematic display inside the ring.
            extent = max(1.0, float(np.max(np.hypot(
                v['contents_x'], v['contents_y']), initial=0)))
            vesicle_artists.append(ax1.scatter(
                0.8*v['contents_x']/extent + v['cx'],
                0.8*v['contents_y']/extent + v['cy'], c='magenta', s=9))
        nucleus_plot.set_color('purple' if state['proxy'] > 0.4 else 'darkblue')
        status.set_text(f"Frame {f}; seed {seed}\n"
                        f"ATP: {state['atp']:.1f} a.u.\n"
                        f"Proxy: {state['proxy']*100:.1f}%\n"
                        f"Formed / delivered: {state['formed']} / {state['delivered']}")
        line_atp.set_data(history_time[:f], history_atp[:f])
        line_proxy.set_data(history_time[:f], history_mapk[:f])
        line_receptors.set_data(history_time[:f], history_receptors[:f])

    draw(frame)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches='tight')
    if animate:
        ani = animation.FuncAnimation(fig, draw, frames=sorted(states),
                                      interval=40, blit=False, repeat=False)
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--frames', type=int, default=TIME_STEPS)
    parser.add_argument('--snapshot', type=int, default=330)
    parser.add_argument('--output', type=Path, default=Path('Figure_1.png'))
    parser.add_argument('--history', type=Path, default=Path('simulation_history.csv'))
    parser.add_argument('--animate', action='store_true')
    args = parser.parse_args()
    states = simulate(args.seed, args.frames, args.snapshot, args.animate)
    save_history(args.history)
    make_dashboard(states, args.snapshot, args.seed, args.output, args.animate)
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}, '
          f'Matplotlib {plt.matplotlib.__version__}')


if __name__ == '__main__':
    main()
