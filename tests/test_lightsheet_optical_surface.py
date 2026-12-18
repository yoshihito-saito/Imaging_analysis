import numpy as np
from lightsheet.optical_surface import supported_pulls


def test_supported_offsets_point_from_optical_wall_to_atlas():
    rows=[dict(source_plane_y_mm=4.,locations=[
        dict(source="atlas",status="measured",tissue_step=True,zx_mm=[3.+i*.12,4.],
             normal_zx=[0.,1.],optical_offset_mm=.22) for i in range(5)])]
    anchors=supported_pulls(rows)
    assert len(anchors)==5
    np.testing.assert_allclose(anchors[2]["target_xyz_mm"],[4.22,4.,3.24])
    np.testing.assert_allclose(anchors[2]["pull_xyz_mm"],[-.22,0.,0.])


def test_isolated_optical_edges_and_unsupported_tissue_are_rejected():
    rows=[dict(source_plane_y_mm=3.,locations=[
        dict(source="atlas",status="measured",tissue_step=(i!=1),zx_mm=[3.,4.+i*.10],
             normal_zx=[1.,0.],optical_offset_mm=.3) for i in range(3)])]
    assert not supported_pulls(rows)
