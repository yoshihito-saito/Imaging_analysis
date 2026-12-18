import numpy as np

from lightsheet.component_registration import optical_pieces, pieces


def test_separated_tissue_pieces_persist_across_optical_cutoffs():
    z,x = np.indices((90,140))
    body = ((z-45)/29)**2+((x-44)/30)**2 < 1
    fragment = ((z-46)/13)**2+((x-100)/15)**2 < 1
    raw = np.where(body|fragment, 72, 2).astype("f4")
    components, thresholds = optical_pieces(raw, .04)
    assert len(components) == 3 and thresholds[0] < thresholds[1] < thresholds[2]
    for regions in components:
        assert set(np.unique(regions)) == {0, 1, 2}
        assert regions[45, 44] != regions[46, 100]
        assert regions[45, 44] and regions[46, 100] and not regions[45, 79]


def test_minimum_area_uses_physical_spacing():
    mask = np.zeros((12, 14), bool)
    mask[1:6, 1:6] = True
    mask[8:10, 10:12] = True
    regions = pieces(mask, .1, min_area=.2)
    assert regions[2, 2] == 1 and regions[9, 11] == 0
