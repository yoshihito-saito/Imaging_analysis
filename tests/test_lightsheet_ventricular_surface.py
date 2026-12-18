from itertools import product

import numpy as np

from lightsheet.ventricular_surface import (
    corroborating_step, optical_compartment, ordered_walls, persistent_wall_patches,
)


def test_ordered_walls_matches_exhaustive_energy_with_adjacent_columns():
    cost = np.array([[[1.,-.5,-1.,1.,.5],[1.,1.,-.5,-.5,1.]]])
    entry = np.array([[[0.,-.5,0.,0.,0.],[0.,0.,-.5,0.,0.]]])
    exit = np.zeros_like(cost)
    lower,upper = ordered_walls(cost,entry,exit,np.ones(3))
    def energy(walls):
        a,b,c,d = walls
        return (cost[0,0,a+1:b+1].sum()+cost[0,1,c+1:d+1].sum()
                +entry[0,0,a]+entry[0,1,c]+.5*(abs(a-c)+abs(b-d)))
    possible=[v for v in product(range(4),repeat=4) if v[0]<=v[1] and v[2]<=v[3]]
    assert energy([lower[0,0],upper[0,0],lower[0,1],upper[0,1]])==min(map(energy,possible))


def test_connected_compartment_tracks_lateral_wall_around_a_bright_inclusion():
    z,y,x = np.indices((19,22,146))
    edge = 45+z*.24+y*.18
    lumen = (x>edge)&(x<=edge+34)
    # The lumen stays partly bright, including a fluorescent internal fold.
    intensity = np.where(lumen,47.,92.)+x*.1+z*.2
    intensity[lumen & (x>edge+13) & (x<edge+20) & (y>3) & (y<16)] += 39
    for shift in (0,7):
        rolled = np.roll(intensity,shift,axis=2)
        s = optical_compartment(rolled,[.025,.025,.016])
        expected = edge[s["zs"][:,None],s["ys"],0]+shift
        assert np.mean(s["supported"])>.8
        assert np.max(abs(s["entry"]-expected)) < 3.5
        assert np.median(s["exit"]-s["entry"]) > 28


def test_constant_volume_supplies_no_optical_wall():
    s = optical_compartment(np.full((13,17,90),42),[.03,.03,.025])
    assert not s["supported"].any()


def test_other_channel_check_can_find_a_displaced_wall_or_disagree():
    x = np.arange(-85,86)*.008
    def patch(offset):
        return np.broadcast_to(10+55/(1+np.exp((x-offset)/.015)),(11,12,len(x)))
    r = corroborating_step(patch(.23),.008,.039)
    assert r["status"]=="measured" and abs(r["offset_mm"]-.23)<.012
    split = np.concatenate([patch(.03),patch(.21)],axis=1)
    assert corroborating_step(split,.008,.039)["status"]=="AP halves disagree"
    assert corroborating_step(np.ones_like(split),.008,.039)["offset_mm"] is None


def test_persistent_wall_requires_adjacent_planes_and_preserves_direction():
    atlas = np.full((10,19), 11.)
    optical = atlas.copy()
    optical[1:4,1:8] += .24
    optical[5:8,1:8] -= .23
    optical[1:8,12:14] += .40  # Two AP columns cannot establish continuity.
    optical[8,12:19] -= .22  # One DV row.
    support = np.ones_like(optical, dtype=bool)
    found = persistent_wall_patches(optical,atlas,support,[.04,.04])
    assert np.all(found[1:4,1:8] > 0) and np.all(found[5:8,1:8] < 0)
    assert not found[:,10:].any()
    support[:,4] = False
    assert not persistent_wall_patches(optical,atlas,support,[.04,.04]).any()
