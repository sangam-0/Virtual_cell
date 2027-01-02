NMJN-2027-OA-002 — Revised virtual-cell computational supplement

Files:
  virtual_cell_revised.py      Executable Python source (Appendix A)
  test_virtual_cell.py         Seven targeted unit/verification tests
  simulation_history.csv       Recorded numerical trajectories (1,000 frames, seed 42)
  Figure_1.png                 Actual simulation snapshot at frame 330, 300 dpi
  verification_results.txt     Actual test runner output
  verify_multiseed.py         Per-frame invariant checks across seeds 0–49
  multiseed_verification.csv  Seed-level results and radial diagnostics
  multiseed_report.txt        Actual multi-seed verification summary
  requirements.txt            Library versions used in the verified run

Tested environment: Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8.

Run in a terminal from the extracted folder:
  python -m pip install -r requirements.txt
  python test_virtual_cell.py
  python verify_multiseed.py
  python virtual_cell_revised.py --seed 42 --frames 1000 --snapshot 330

To replay precomputed states with the optional interactive window:
  python virtual_cell_revised.py --seed 42 --frames 1000 --snapshot 330 --animate

These results establish targeted software verification and repeatability
under the tested configuration only. This is an illustrative proof of
concept, not experimental data, a calibrated bioenergetic model, an
executed quantitative drug-target model, or a biological validation.

The boundary diagnostic is descriptive, not an invariant: reversal can overshoot the radial thresholds. All 50 runs passed selected invariants but all exceeded the outer threshold at least once and 2 had a free ligand inside the nominal cell radius. No biological or parameter-sensitivity validation is claimed.
