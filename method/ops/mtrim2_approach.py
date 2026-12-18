from pathlib import Path
import json, math, sys, os, collections
import numpy as np
import cv2
from mtrim2_net import region, probability, parse, SIDE

PLANE = 0.91


def intrinsic(e):
    cam = e.sim.model.camera_name2id("agentview")
    m = e.sim.model
    assert m.cam_bodyid[cam] == 0
    xyz = e.sim.data.cam_xpos[cam].copy()
    rot = e.sim.data.cam_xmat[cam].copy().reshape(3, 3)
    focal = SIDE / 2 / np.tan(np.deg2rad(m.cam_fovy[cam] / 2))
    return (xyz, rot, float(focal))


def xy(camera, center):
    (p, r, f) = camera
    (u, v) = center
    axis = r @ np.array([((SIDE - 1) / 2.0 - u) / f, ((SIDE - 1) / 2.0 - v) / f, -1.0])
    assert axis[2] < 0 and p[2] > PLANE
    return (p + axis * ((PLANE - p[2]) / axis[2]))[:2]


def locate(module, text, command, img, camera):
    order = parse(text, command, module.names)
    prob = probability(module.model, img)
    (roi, info) = region(prob, order, img.shape)
    if roi is None:
        return None
    peaks = prob.argmax(0)
    ans = []
    for k in order:
        seg = ((peaks == k) & (prob[k] >= 0.45)).astype("uint8")
        (count, labels, stats, com) = cv2.connectedComponentsWithStats(seg, connectivity=8)
        assert count > 1
        center = com[1 + int(stats[1:, -1].argmax())]
        ans.append(xy(camera, center))
    return np.array(ans)
