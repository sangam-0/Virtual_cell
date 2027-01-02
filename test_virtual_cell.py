"""Targeted software verification tests; not biological validation."""
import unittest
import numpy as np
import virtual_cell_revised as m

class VirtualCellTests(unittest.TestCase):
    def test_angular_indices_and_binding(self):
        for idx in [0, 1, 37, 38, 75, 112, 149]:
            with self.subTest(slot=idx):
                m.initialize()
                theta = m.angles[idx]
                self.assertEqual(m.membrane_index(np.arctan2(np.sin(theta), np.cos(theta))), idx)
                m.membrane_types[:] = 0
                m.membrane_types[idx] = 3
                m.active_ligands[:] = False
                m.active_ligands[0] = True
                m.x_lig[0], m.y_lig[0] = 10*np.cos(theta), 10*np.sin(theta)
                m.check_binding()
                self.assertEqual(m.bound_ligand_map[idx], 0)
                self.assertEqual(m.receptor_states.sum(), 1)
        for theta, expected in [(0,0), (np.pi/2,38), (np.pi,75),
                                (-np.pi/2,112), (-1e-6,0), (2*np.pi+1e-6,0)]:
            self.assertEqual(m.membrane_index(theta), expected)

    def test_circular_cluster_formation(self):
        for inds, expected in [([149,0,1], 0), ([29,30,31], 2*np.pi*30/150)]:
            m.initialize()
            for i, idx in enumerate(inds):
                m.receptor_states[idx] = 1
                m.bound_ligand_map[idx] = i
                m.x_lig[i], m.y_lig[i] = m.x_mem[idx], m.y_mem[idx]
            m.check_endocytosis()
            self.assertEqual(len(m.vesicles), 1)
            v = m.vesicles[0]
            self.assertAlmostEqual(v['cx'], 8*np.cos(expected))
            self.assertAlmostEqual(v['cy'], 8*np.sin(expected))
            self.assertTrue(np.all(~m.active_membrane_slots[inds]))

    def test_synchronous_atp_and_bounds(self):
        m.initialize()
        m.produce_atp()
        self.assertAlmostEqual(m.atp_level, 101.25)
        self.assertTrue(all(x['activity'] == 0.75 for x in m.mitochondria))
        m.atp_level = 199.99
        m.produce_atp()
        self.assertEqual(m.atp_level, 200)
        m.atp_level = 0.1
        self.assertFalse(m.consume_atp(0.2))
        self.assertEqual(m.atp_level, 0.1)

    def test_signal_cap_and_decay(self):
        m.initialize()
        m.second_messenger_level = 99
        m.receptor_states[:4] = 1
        m.process_signaling()
        self.assertAlmostEqual(m.second_messenger_level, 96)
        self.assertAlmostEqual(m.mapk_proxy, 0.96)
        m.second_messenger_level = 1
        m.receptor_states[:] = 0
        m.process_signaling()
        self.assertEqual(m.mapk_proxy, 0)

    def test_delivery_stops_atp_consumption(self):
        m.initialize()
        m.vesicles.append(dict(cx=1.5, cy=0, vx=0, vy=0, captured=True))
        m.transport_vesicles()
        self.assertEqual(m.vesicles_delivered, 1)
        self.assertEqual(len(m.vesicles), 0)
        self.assertAlmostEqual(m.atp_level, 99.8)
        m.transport_vesicles()
        self.assertAlmostEqual(m.atp_level, 99.8)

    def test_queue_delays(self):
        m.initialize()
        m.gene_queue.append(dict(type='receptor', stage='transcribing', timer=50))
        for _ in range(49):
            m.process_gene_expression()
        self.assertEqual(m.gene_queue[0]['stage'], 'transcribing')
        m.process_gene_expression()
        self.assertEqual(m.gene_queue[0]['timer'], 80)
        for _ in range(79):
            m.process_gene_expression()
        self.assertEqual(m.protein_inventory['receptor'], 0)
        m.process_gene_expression()
        self.assertEqual(m.protein_inventory['receptor'], 1)

    def test_repeated_simulation_and_invariants(self):
        results = []
        for _ in range(2):
            states = m.simulate(seed=42, frames=1000, snapshot_frame=330)
            results.append(np.array([m.history_atp, m.history_mapk,
                m.history_receptors, m.history_formed, m.history_delivered]))
            self.assertEqual(m.history_time, list(range(1,1001)))
            self.assertTrue(np.all((results[-1][0]>=0)&(results[-1][0]<=200)))
            self.assertTrue(np.all((results[-1][1]>=0)&(results[-1][1]<=100)))
            self.assertTrue(np.all(results[-1][3] >= results[-1][4]))
            self.assertEqual(states[330]['formed'] - states[330]['delivered'],
                             len(states[330]['vesicles']))
        np.testing.assert_array_equal(results[0], results[1])

if __name__ == '__main__':
    unittest.main(verbosity=2)
