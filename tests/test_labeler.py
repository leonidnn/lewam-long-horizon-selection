import numpy as np

from lewam_oracle import labeler


def test_select_modes():
    cost = np.array([0.3, 0.1, 0.2, 0.4])
    lab = dict(reach=np.array([0, 0, 1, 1.]), dist_true=np.array([0.5, 0.2, 0.9, 0.1]), cost_real=np.array([0.2, 0.3, 0.1, 0.4]))
    assert labeler.select("learned", cost) == 1
    assert labeler.select("privileged", cost, lab) == 3          # reaching first, then the smaller true distance
    assert labeler.select("real_frame", cost, lab) == 2
    lab0 = dict(lab, reach=np.zeros(4))
    assert labeler.select("privileged", cost, lab0) == 3          # nothing reaches: smallest true distance
