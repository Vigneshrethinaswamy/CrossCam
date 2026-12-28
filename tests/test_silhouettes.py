import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from silhouettes import BACKGROUND_BGR, cut_out, polygons


def test_cut_out_hides_only_the_background_and_outline_is_offset():
    crop = np.full((20, 10, 3), 7, np.uint8)
    mask = np.zeros((20, 10), bool)
    mask[5:15, 2:8] = True
    result = cut_out(crop, mask)
    assert tuple(result[0, 0]) == BACKGROUND_BGR and tuple(result[10, 5]) == (7, 7, 7)
    assert min(x for x, _ in polygons(mask, 100, 200)[0]) == 102
