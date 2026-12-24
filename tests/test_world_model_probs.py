import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.world_model import KairosWorldModel


class TestWorldModelProbs(unittest.TestCase):
    def test_simulate_shock_quantiles_and_calibrated_probs(self):
        wm = KairosWorldModel()
        self.assertEqual(len(wm.aci_state), 3)

        cases = [
            (36, "2023-d36 dry", 0.0, 0.0),
            (36, "2023-d36 dry", -30.0, 2.0),
            (21, "2023-d21 monsoon", 0.0, 0.0),
            (21, "2023-d21 monsoon", -30.0, 2.0),
        ]
        for base_dekad, label, rain_delta, temp_delta in cases:
            with self.subTest(label=label, rain_delta=rain_delta, temp_delta=temp_delta):
                out = wm.simulate_shock(
                    rain_delta=rain_delta,
                    temp_delta=temp_delta,
                    base_year=2023,
                    base_dekad=base_dekad,
                    n_ensemble=500,
                )
                tids = list(out["taluka_ids"])
                self.assertEqual(len(tids), 76)
                self.assertTrue(all(str(t).startswith("MH_") for t in tids))

                for k in ["sm_med", "sm_p05", "sm_p95", "vpd_med"]:
                    self.assertIn(k, out["physical_mc"])
                    self.assertEqual(len(out["physical_mc"][k]), 76)

                for h in ["flash_20d", "seasonal_1m", "seasonal_3m"]:
                    hd = out[h]
                    for qk in ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]:
                        self.assertIn(qk, hd)
                        self.assertTrue(np.isfinite(hd[qk]).all())
                    self.assertEqual(hd["quantiles"].shape, (76, 7))
                    self.assertTrue(np.all(np.diff(hd["quantiles"], axis=1) >= -1e-12))
                    self.assertTrue(np.all(hd["aci_lo"] <= hd["aci_hi"]))

                    pm, ps = hd["prob_mod"], hd["prob_sev"]
                    self.assertEqual(pm.shape, (76,))
                    self.assertEqual(ps.shape, (76,))
                    self.assertTrue(np.isfinite(pm).all() and np.isfinite(ps).all())
                    self.assertTrue(np.all((pm >= 0.0) & (pm <= 1.0)))
                    self.assertTrue(np.all((ps >= 0.0) & (ps <= 1.0)))
                    self.assertTrue(np.all(pm >= ps - 1e-12), f"{label} {h}: prob_mod < prob_sev")


if __name__ == "__main__":
    unittest.main()
