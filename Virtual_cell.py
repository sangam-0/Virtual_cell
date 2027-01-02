001 &quot;&quot;&quot;Revised illustrative virtual-cell simulation; not a predictive biological model.&quot;&quot;&quot;
002 import numpy as np
003 import matplotlib.pyplot as plt
004 import matplotlib.animation as animation
005 import argparse
006 import csv
007 import copy
008 import sys
009 from pathlib import Path
010 from matplotlib.collections import LineCollection
011
012 # ==========================================
013 # 1. ILLUSTRATIVE SIMULATION PARAMETERS
014 # ==========================================
015 CELL_RADIUS = 10.0
016 N_MEMBRANE_SLOTS = 150
017
018 LIPID_RATIO = 0.50
019 CHANNEL_RATIO = 0.10
020 PUMP_RATIO = 0.10
021 RECEPTOR_RATIO = 0.30
022
023 N_LIGANDS = 40
024 LIGAND_SPEED = 0.12
025
026 CLUSTER_SIZE = 3
027 CLUSTER_ANGLE_SPAN = 0.35
028
029 N_MICROTUBULES = 12
030 MOTOR_SPEED = 0.08
031 CAPTURE_RADIUS = 1.5
032
033 INITIAL_ATP = 100
034 MAX_ATP = 200
035 N_MITOCHONDRIA = 5
036 ATP_PRODUCTION_RATE = 0.5
037 ATP_COST_MOTOR = 0.2
038
039 MAX_SECOND_MESSENGER = 100.0
040 SIGNAL_DECAY = 0.04
041
042 TRANSCRIPTION_TIME = 50
043 TRANSLATION_TIME = 80
044 GENE_INIT_PROB = 0.25
045 SIGNAL_THRESHOLD = 0.5
046
047 TIME_STEPS = 1000
048 RANDOM_SEED = 42
049
050 # ==========================================
051 # 2. INITIALIZE SYSTEMS
052 # ==========================================
053 def generate_solutes(count, min_r, max_r):
054 r = np.sqrt(np.random.rand(count)) * (max_r - min_r) + min_r
055 theta = 2 * np.pi * np.random.rand(count)
056 return r * np.cos(theta), r * np.sin(theta)
057
058 def initialize(seed=RANDOM_SEED):
059 global angles, membrane_types, x_lipid_out, y_lipid_out, x_lipid_in, y_lipid_in
060 global x_mem, y_mem, receptor_states, bound_ligand_map, active_membrane_slots,
microtubules
061 global x_lig, y_lig, vx_lig, vy_lig, active_ligands, vesicles
062 global vesicles_delivered, vesicles_formed, lysosomes, atp_level, mitochondria,

15

second_messenger_level
063 global mapk_proxy, nucleus, gene_queue, protein_inventory, history_time, history_atp
064 global history_mapk, history_receptors, history_delivered, history_formed
065 np.random.seed(seed)
066 angles = np.linspace(0, 2 * np.pi, N_MEMBRANE_SLOTS, endpoint=False)
067 membrane_types = np.zeros(N_MEMBRANE_SLOTS, dtype=int)
068 n_channels = int(N_MEMBRANE_SLOTS * CHANNEL_RATIO)
069 n_pumps = int(N_MEMBRANE_SLOTS * PUMP_RATIO)
070 n_receptors = int(N_MEMBRANE_SLOTS * RECEPTOR_RATIO)
071
072 all_indices = np.arange(N_MEMBRANE_SLOTS)
073 np.random.shuffle(all_indices)
074 membrane_types[all_indices[:n_channels]] = 1
075 membrane_types[all_indices[n_channels:n_channels+n_pumps]] = 2
076 membrane_types[all_indices[n_channels+n_pumps:n_channels+n_pumps+n_receptors]] = 3
077
078 x_lipid_out = (CELL_RADIUS + 0.3) * np.cos(angles)
079 y_lipid_out = (CELL_RADIUS + 0.3) * np.sin(angles)
080 x_lipid_in = (CELL_RADIUS - 0.3) * np.cos(angles)
081 y_lipid_in = (CELL_RADIUS - 0.3) * np.sin(angles)
082 x_mem = CELL_RADIUS * np.cos(angles)
083 y_mem = CELL_RADIUS * np.sin(angles)
084
085 receptor_states = np.zeros(N_MEMBRANE_SLOTS, dtype=int)
086 bound_ligand_map = {i: -1 for i in range(N_MEMBRANE_SLOTS)}
087 active_membrane_slots = np.ones(N_MEMBRANE_SLOTS, dtype=bool)
088
089 microtubule_angles = np.linspace(0, 2 * np.pi, N_MICROTUBULES, endpoint=False)
090 microtubules = [{&#39;angle&#39;: ang, &#39;x_start&#39;: 0, &#39;y_start&#39;: 0,
091 &#39;x_end&#39;: (CELL_RADIUS - 1.0) * np.cos(ang),
092 &#39;y_end&#39;: (CELL_RADIUS - 1.0) * np.sin(ang)} for ang in
microtubule_angles]
093
094
095 x_lig, y_lig = generate_solutes(N_LIGANDS, CELL_RADIUS + 1.5, CELL_RADIUS + 8.0)
096 vx_lig = np.random.normal(0, LIGAND_SPEED, N_LIGANDS)
097 vy_lig = np.random.normal(0, LIGAND_SPEED, N_LIGANDS)
098 active_ligands = np.ones(N_LIGANDS, dtype=bool)
099
100 vesicles = []
101 vesicles_delivered = 0
102 lysosomes = [{&#39;x&#39;: 1.5 * np.cos(i * 2 * np.pi / 3), &#39;y&#39;: 1.5 * np.sin(i * 2 * np.pi
/ 3), &#39;radius&#39;: 1.2, &#39;contents&#39;: 0} for i in range(3)]
103
104 atp_level = INITIAL_ATP
105 mitochondria = [{&#39;x&#39;: (3 + np.random.rand() * 4) * np.cos(i), &#39;y&#39;: (3 +
np.random.rand() * 4) * np.sin(i), &#39;activity&#39;: 1.0} for i in np.linspace(0, 2*np.pi,
N_MITOCHONDRIA, endpoint=False)]
106
107 second_messenger_level = 0.0
108 mapk_proxy = 0.0
109
110 nucleus = {&#39;x&#39;: 0, &#39;y&#39;: 0, &#39;radius&#39;: 2.0}
111 gene_queue = []
112 protein_inventory = {&#39;receptor&#39;: 0, &#39;cargo&#39;: 0}
113
114 history_time = []
115 history_delivered = []
116 history_formed = []
117 vesicles_formed = 0
118 history_atp = []
119 history_mapk = []
120 history_receptors = []
121
122 # ==========================================
123 # 3. COMPUTATIONAL UPDATE FUNCTIONS
124 # ==========================================
125 def produce_atp():
126 global atp_level
127 atp_previous = atp_level
128 demand_factor = max(0.2, 1.0 - atp_previous / MAX_ATP)
129 total_production = sum(
130 ATP_PRODUCTION_RATE * m[&#39;activity&#39;] * demand_factor
131 for m in mitochondria
132 )
133 for mito in mitochondria:
134 mito[&#39;activity&#39;] = 0.5 + 0.5 * demand_factor
135 atp_level = min(MAX_ATP, atp_previous + total_production)
136

16

137
138 def consume_atp(amount):
139 global atp_level
140 if atp_level &gt;= amount:
141 atp_level -= amount
142 return True
143 return False
144
145 def process_signaling():
146 global second_messenger_level, mapk_proxy
147 bound_count = np.sum(receptor_states == 1)
148 signal_input = bound_count * 3.0
149 second_messenger_level = min(MAX_SECOND_MESSENGER, second_messenger_level +
signal_input)
150 second_messenger_level = max(0.0, second_messenger_level - SIGNAL_DECAY *
MAX_SECOND_MESSENGER)
151 mapk_proxy = second_messenger_level / MAX_SECOND_MESSENGER
152
153 if mapk_proxy &gt; SIGNAL_THRESHOLD and np.random.rand() &lt; GENE_INIT_PROB:
154 gene_queue.append({&#39;type&#39;: np.random.choice([&#39;receptor&#39;, &#39;cargo&#39;]), &#39;stage&#39;:
&#39;transcribing&#39;, &#39;timer&#39;: TRANSCRIPTION_TIME})
155
156 def process_gene_expression():
157 for gene in gene_queue[:]:
158 gene[&#39;timer&#39;] -= 1
159 if gene[&#39;timer&#39;] &lt;= 0:
160 if gene[&#39;stage&#39;] == &#39;transcribing&#39;:
161 gene[&#39;stage&#39;] = &#39;translating&#39;
162 gene[&#39;timer&#39;] = TRANSLATION_TIME
163 elif gene[&#39;stage&#39;] == &#39;translating&#39;:
164 protein_inventory[gene[&#39;type&#39;]] += 1
165 gene_queue.remove(gene)
166
167 def replenish_membrane_proteins():
168 global active_membrane_slots
169 if protein_inventory[&#39;receptor&#39;] &gt; 0:
170 empty_slots = np.where(~active_membrane_slots &amp; (membrane_types == 3))[0]
171 if len(empty_slots) &gt; 0:
172 active_membrane_slots[empty_slots[0]] = True
173 protein_inventory[&#39;receptor&#39;] -= 1
174
175 def membrane_index(theta):
176 normalized = theta % (2 * np.pi)
177 return int(np.round(normalized / (2 * np.pi) * N_MEMBRANE_SLOTS)) % N_MEMBRANE_SLOTS
178
179
180 def circular_mean(cluster_angles):
181 return np.arctan2(
182 np.mean(np.sin(cluster_angles)), np.mean(np.cos(cluster_angles))
183 ) % (2 * np.pi)
184
185
186 def check_binding():
187 for i in range(N_LIGANDS):
188 if not active_ligands[i]: continue
189 r = np.sqrt(x_lig[i]**2 + y_lig[i]**2)
190 if CELL_RADIUS - 0.8 &lt; r &lt; CELL_RADIUS + 0.8:
191 theta = np.arctan2(y_lig[i], x_lig[i])
192 idx = membrane_index(theta)
193 if membrane_types[idx] == 3 and receptor_states[idx] == 0 and
active_membrane_slots[idx]:
194 receptor_states[idx] = 1
195 bound_ligand_map[idx] = i
196 active_ligands[i] = False
197 x_lig[i] = x_mem[idx]
198 y_lig[i] = y_mem[idx]
199
200 def check_endocytosis():
201 bound_indices = np.where((receptor_states == 1) &amp; active_membrane_slots)[0]
202 if len(bound_indices) &gt;= CLUSTER_SIZE:
203 bound_angles = np.sort(angles[bound_indices])
204 for i in range(len(bound_angles)):
205 span = (bound_angles[(i + CLUSTER_SIZE - 1) % len(bound_angles)] -
bound_angles[i]) % (2 * np.pi)
206 if span &lt; CLUSTER_ANGLE_SPAN:
207 cluster_angles = [bound_angles[(i + j) % len(bound_angles)] for j in
range(CLUSTER_SIZE)]
208 trigger_vesicle_formation(cluster_angles)
209 return

17

210
211 def trigger_vesicle_formation(cluster_angles):
212 cluster_indices = [np.where(np.isclose(angles, ang, atol=0.01))[0][0] for ang in
cluster_angles]
213 global vesicles_formed
214 mean_theta = circular_mean(cluster_angles)
215 vesicles_formed += 1
216 vesicle_cx = (CELL_RADIUS - 2.0) * np.cos(mean_theta)
217 vesicle_cy = (CELL_RADIUS - 2.0) * np.sin(mean_theta)
218
219 v_lig_x, v_lig_y = [], []
220 for idx in cluster_indices:
221 lig_idx = bound_ligand_map[idx]
222 if lig_idx != -1:
223 v_lig_x.append(x_lig[lig_idx] - vesicle_cx)
224 v_lig_y.append(y_lig[lig_idx] - vesicle_cy)
225 active_ligands[lig_idx] = False
226 x_lig[lig_idx], y_lig[lig_idx] = 999, 999
227 active_membrane_slots[idx] = False
228 receptor_states[idx] = 0
229 bound_ligand_map[idx] = -1
230
231 vesicle_angles = np.linspace(0, 2 * np.pi, 20)
232 vesicles.append({
233 &#39;cx&#39;: vesicle_cx, &#39;cy&#39;: vesicle_cy, &#39;vx&#39;: 0, &#39;vy&#39;: 0,
234 &#39;lipids_x&#39;: 1.2 * np.cos(vesicle_angles),
235 &#39;lipids_y&#39;: 1.2 * np.sin(vesicle_angles),
236 &#39;contents_x&#39;: np.array(v_lig_x), &#39;contents_y&#39;: np.array(v_lig_y),
237 &#39;captured&#39;: False
238 })
239
240 def transport_vesicles():
241 global vesicles_delivered
242 for v in vesicles[:]:
243 if v[&#39;captured&#39;]:
244 if not consume_atp(ATP_COST_MOTOR): continue
245 v[&#39;cx&#39;] += v[&#39;vx&#39;]
246 v[&#39;cy&#39;] += v[&#39;vy&#39;]
247 for lyso in lysosomes:
248 if np.sqrt((v[&#39;cx&#39;] - lyso[&#39;x&#39;])**2 + (v[&#39;cy&#39;] - lyso[&#39;y&#39;])**2) &lt;
lyso[&#39;radius&#39;] + 1.2:
249 lyso[&#39;contents&#39;] += 1
250 vesicles_delivered += 1
251 vesicles.remove(v)
252 break
253 else:
254 v_angle = np.arctan2(v[&#39;cy&#39;], v[&#39;cx&#39;])
255 closest_mt = microtubules[np.argmin([np.abs((v_angle - mt[&#39;angle&#39;] + np.pi)
% (2 * np.pi) - np.pi) for mt in microtubules])]
256 dist_to_mt = np.sqrt((v[&#39;cx&#39;] - (v[&#39;cx&#39;]*np.cos(closest_mt[&#39;angle&#39;]) +
v[&#39;cy&#39;]*np.sin(closest_mt[&#39;angle&#39;]))*np.cos(closest_mt[&#39;angle&#39;]))**2 +
257 (v[&#39;cy&#39;] - (v[&#39;cx&#39;]*np.cos(closest_mt[&#39;angle&#39;]) +
v[&#39;cy&#39;]*np.sin(closest_mt[&#39;angle&#39;]))*np.sin(closest_mt[&#39;angle&#39;]))**2)
258 if dist_to_mt &lt; CAPTURE_RADIUS and np.sqrt(v[&#39;cx&#39;]**2 + v[&#39;cy&#39;]**2) &gt; 3.0:
259 v[&#39;captured&#39;] = True
260 v[&#39;vx&#39;] = -np.cos(closest_mt[&#39;angle&#39;]) * MOTOR_SPEED
261 v[&#39;vy&#39;] = -np.sin(closest_mt[&#39;angle&#39;]) * MOTOR_SPEED
262
263 def step(frame):
264 global x_lig, y_lig, vx_lig, vy_lig
265
266 produce_atp()
267 process_gene_expression()
268 process_signaling()
269 replenish_membrane_proteins()
270
271 for i in range(N_LIGANDS):
272 if active_ligands[i]:
273 x_lig[i] += vx_lig[i]
274 y_lig[i] += vy_lig[i]
275 r = np.sqrt(x_lig[i]**2 + y_lig[i]**2)
276 if r &gt; CELL_RADIUS + 8.0 or r &lt; CELL_RADIUS + 0.8:
277 vx_lig[i] *= -1; vy_lig[i] *= -1
278 vx_lig[i] += np.random.normal(0, 0.02)
279 vy_lig[i] += np.random.normal(0, 0.02)
280
281 check_binding()
282 check_endocytosis()
283 transport_vesicles()

18

284
285
286 history_time.append(frame)
287 history_atp.append(atp_level)
288 history_mapk.append(mapk_proxy * 100)
289 history_receptors.append(int(np.sum(receptor_states == 1)))
290 history_delivered.append(vesicles_delivered)
291 history_formed.append(vesicles_formed)
292
293
294 def snapshot():
295 return copy.deepcopy(dict(
296 x=x_lig[active_ligands], y=y_lig[active_ligands],
297 active=active_membrane_slots, receptors=receptor_states,
298 vesicles=vesicles, atp=atp_level, proxy=mapk_proxy,
299 genes=len(gene_queue), inventory=protein_inventory,
300 delivered=vesicles_delivered, formed=vesicles_formed))
301
302
303 def simulate(seed=RANDOM_SEED, frames=TIME_STEPS, snapshot_frame=330,
304 record_all=False):
305 if not 1 &lt;= snapshot_frame &lt;= frames:
306 raise ValueError(&quot;snapshot_frame must be in 1..frames&quot;)
307 initialize(seed)
308 states = {}
309 for frame in range(1, frames + 1):
310 step(frame)
311 if record_all or frame == snapshot_frame:
312 states[frame] = snapshot()
313 return states
314
315
316 def save_history(path):
317 with open(path, &#39;w&#39;, newline=&#39;&#39;) as f:
318 writer = csv.writer(f)
319 writer.writerow([&#39;frame&#39;, &#39;ATP_au&#39;, &#39;MAPK_associated_proxy_percent&#39;,
320 &#39;bound_receptors&#39;, &#39;vesicles_formed&#39;, &#39;vesicles_delivered&#39;])
321 writer.writerows(zip(history_time, history_atp, history_mapk,
322 history_receptors, history_formed, history_delivered))
323
324
325 def make_dashboard(states, frame, seed, output, animate=False):
326 plt.rcParams.update({&#39;font.size&#39;: 14, &#39;axes.titlesize&#39;: 15,
327 &#39;axes.labelsize&#39;: 13, &#39;xtick.labelsize&#39;: 12,
328 &#39;ytick.labelsize&#39;: 12})
329 fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6),
330 gridspec_kw={&#39;width_ratios&#39;: [1, 1.05]})
331 ax1.set(xlim=(-19, 19), ylim=(-19, 19), aspect=&#39;equal&#39;,
332 title=&#39;A. Spatial cell abstraction&#39;)
333 ax1.set_xlabel(&#39;x (μm)&#39;)
334 ax1.set_ylabel(&#39;y (μm)&#39;)
335 nucleus_plot = plt.Circle((0, 0), nucleus[&#39;radius&#39;], color=&#39;darkblue&#39;, alpha=0.6)
336 ax1.add_patch(nucleus_plot)
337 ax1.scatter([m[&#39;x&#39;] for m in mitochondria], [m[&#39;y&#39;] for m in mitochondria],
338 c=&#39;red&#39;, s=55, edgecolors=&#39;darkred&#39;, label=&#39;Mitochondria&#39;)
339 ax1.add_collection(LineCollection(
340 [[(mt[&#39;x_start&#39;], mt[&#39;y_start&#39;]), (mt[&#39;x_end&#39;], mt[&#39;y_end&#39;])]
341 for mt in microtubules], colors=&#39;gray&#39;, linewidths=0.8, alpha=0.55))
342 ax1.scatter([l[&#39;x&#39;] for l in lysosomes], [l[&#39;y&#39;] for l in lysosomes],
343 c=&#39;gold&#39;, s=70, edgecolors=&#39;orange&#39;, marker=&#39;s&#39;)
344 ax1.scatter(np.concatenate([x_lipid_out, x_lipid_in]),
345 np.concatenate([y_lipid_out, y_lipid_in]), c=&#39;cyan&#39;, s=3)
346 mem_plot = ax1.scatter(x_mem, y_mem, s=18, edgecolors=&#39;black&#39;, linewidths=0.2)
347 lig_plot = ax1.scatter([], [], c=&#39;magenta&#39;, s=12, zorder=5)
348 status = ax1.text(0.02, 0.98, &#39;&#39;, transform=ax1.transAxes, va=&#39;top&#39;,
349 fontsize=11, bbox=dict(facecolor=&#39;white&#39;, alpha=0.85))
350 ax2.set(xlim=(0, len(history_time) if animate else frame), ylim=(0, 210),
351 title=&#39;B. Computational state trajectories&#39;,
352 xlabel=&#39;Simulation frame&#39;, ylabel=&#39;ATP (a.u.) / proxy (%)&#39;)
353 ax2.grid(alpha=0.2)
354 ax3 = ax2.twinx()
355 ax3.set(ylim=(0, N_LIGANDS), ylabel=&#39;Bound receptor count&#39;)
356 line_atp, = ax2.plot([], [], color=&#39;crimson&#39;, label=&#39;ATP (a.u.)&#39;)
357 line_proxy, = ax2.plot([], [], color=&#39;purple&#39;, label=&#39;MAPK-associated proxy (%)&#39;)
358 line_receptors, = ax3.plot([], [], color=&#39;darkorange&#39;, label=&#39;Bound receptors&#39;)
359 ax2.legend(handles=[line_atp, line_proxy, line_receptors],
360 loc=&#39;upper left&#39;, fontsize=11)
361 vesicle_artists = []
362

19

363 def draw(f):
364 state = states[f]
365 lig_plot.set_offsets(np.c_[state[&#39;x&#39;], state[&#39;y&#39;]])
366 colors = []
367 for i, t in enumerate(membrane_types):
368 if not state[&#39;active&#39;][i]:
369 colors.append(&#39;white&#39;)
370 elif t == 0:
371 colors.append(&#39;cyan&#39;)
372 elif t == 1:
373 colors.append(&#39;green&#39;)
374 elif t == 2:
375 colors.append(&#39;blue&#39;)
376 else:
377 colors.append(&#39;darkred&#39; if state[&#39;receptors&#39;][i] == 1 else &#39;red&#39;)
378 mem_plot.set_color(colors)
379 for artist in vesicle_artists:
380 artist.remove()
381 vesicle_artists.clear()
382 for v in state[&#39;vesicles&#39;]:
383 vesicle_artists.append(ax1.scatter(
384 v[&#39;lipids_x&#39;] + v[&#39;cx&#39;], v[&#39;lipids_y&#39;] + v[&#39;cy&#39;],
385 c=&#39;orange&#39; if v[&#39;captured&#39;] else &#39;cyan&#39;, s=9, edgecolors=&#39;black&#39;,
386 linewidths=0.2))
387 # Scale cargo marker offsets for schematic display inside the ring.
388 extent = max(1.0, float(np.max(np.hypot(
389 v[&#39;contents_x&#39;], v[&#39;contents_y&#39;]), initial=0)))
390 vesicle_artists.append(ax1.scatter(
391 0.8*v[&#39;contents_x&#39;]/extent + v[&#39;cx&#39;],
392 0.8*v[&#39;contents_y&#39;]/extent + v[&#39;cy&#39;], c=&#39;magenta&#39;, s=9))
393 nucleus_plot.set_color(&#39;purple&#39; if state[&#39;proxy&#39;] &gt; 0.4 else &#39;darkblue&#39;)
394 status.set_text(f&quot;Frame {f}; seed {seed}\n&quot;
395 f&quot;ATP: {state[&#39;atp&#39;]:.1f} a.u.\n&quot;
396 f&quot;Proxy: {state[&#39;proxy&#39;]*100:.1f}%\n&quot;
397 f&quot;Formed / delivered: {state[&#39;formed&#39;]} / {state[&#39;delivered&#39;]}&quot;)
398 line_atp.set_data(history_time[:f], history_atp[:f])
399 line_proxy.set_data(history_time[:f], history_mapk[:f])
400 line_receptors.set_data(history_time[:f], history_receptors[:f])
401
402 draw(frame)
403 fig.tight_layout()
404 fig.savefig(output, dpi=300, bbox_inches=&#39;tight&#39;)
405 if animate:
406 ani = animation.FuncAnimation(fig, draw, frames=sorted(states),
407 interval=40, blit=False, repeat=False)
408 plt.show()
409 plt.close(fig)
410
411
412 def main():
413 parser = argparse.ArgumentParser(description=__doc__)
414 parser.add_argument(&#39;--seed&#39;, type=int, default=RANDOM_SEED)
415 parser.add_argument(&#39;--frames&#39;, type=int, default=TIME_STEPS)
416 parser.add_argument(&#39;--snapshot&#39;, type=int, default=330)
417 parser.add_argument(&#39;--output&#39;, type=Path, default=Path(&#39;Figure_1.png&#39;))
418 parser.add_argument(&#39;--history&#39;, type=Path, default=Path(&#39;simulation_history.csv&#39;))
419 parser.add_argument(&#39;--animate&#39;, action=&#39;store_true&#39;)
420 args = parser.parse_args()
421 states = simulate(args.seed, args.frames, args.snapshot, args.animate)
422 save_history(args.history)
423 make_dashboard(states, args.snapshot, args.seed, args.output, args.animate)
424 print(f&#39;Python {sys.version.split()[0]}, NumPy {np.__version__}, &#39;
425 f&#39;Matplotlib {plt.matplotlib.__version__}&#39;)
426
427
428 if __name__ == &#39;__main__&#39;:
429 main()
