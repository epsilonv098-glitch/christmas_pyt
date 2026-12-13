#!/usr/bin/env python3
# -*- coding: ascii -*-
"""
ascii_xmas_tree.py
Procedural 3D Christmas tree rendered live as 24-bit-color ASCII.
Pure Python + NumPy software renderer. No images, no assets, no Unicode art.
"""

import argparse
import math
import os
import shutil
import sys
import time

try:
    import numpy as np
except ImportError:
    sys.exit("NumPy is required:  pip install numpy")

# ---------------------------------------------------------------- constants
K_NEEDLE, K_BRANCH, K_TRUNK, K_ORN, K_LIGHT, K_STAR, K_GROUND, K_SKY, K_SNOW = range(9)
TREE_BOT, TREE_TOP = 0.42, 3.05
TREE_SPAN = TREE_TOP - TREE_BOT
BASE_R = 1.32
STAR_C = np.array([0.0, 3.36, 0.0], np.float32)
CAM = np.array([0.0, 1.62, 6.10], np.float32)
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
WARM = np.array([1.00, 0.72, 0.38], np.float32)
LIGHT_COL = np.array([1.00, 0.84, 0.55], np.float32)
CH = [chr(i) for i in range(128)]

RAMPS = {
    K_BRANCH: (".,:;=+", [0.05, 0.10, 0.17, 0.26, 0.38, 0.52]),
    K_TRUNK:  (".,:;|H#", [0.05, 0.10, 0.17, 0.26, 0.38, 0.52]),
    K_ORN:    (".,:oO0@", [0.05, 0.11, 0.20, 0.32, 0.47, 0.64]),
    K_STAR:   (".+*X@",  [0.12, 0.30, 0.50, 0.70]),
    K_GROUND: (" .,:;*", [0.04, 0.10, 0.18, 0.28, 0.42]),
}


def cone_radius(y):
    tt = np.clip((y - TREE_BOT) / TREE_SPAN, 0.0, 1.0)
    return BASE_R * (1.0 - tt) ** 1.12


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)


def unit(v):
    v = np.asarray(v, np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


# ---------------------------------------------------------------- scene build
class Scene:
    def __init__(self, rng, quality, snow_on):
        P, N, C, D, AO, SP, EM, K = [], [], [], [], [], [], [], []

        def sec(p, n, c, d, ao, sp, em, k):
            p = np.asarray(p, np.float32).reshape(-1, 3)
            m = len(p)
            if m == 0:
                return
            def v3(x):
                return np.broadcast_to(np.asarray(x, np.float32), (m, 3))
            def v1(x):
                return np.broadcast_to(np.asarray(x, np.float32), (m,))
            P.append(p); N.append(v3(n)); C.append(v3(c)); D.append(v3(d))
            AO.append(v1(ao)); SP.append(v1(sp)); EM.append(v1(em))
            K.append(np.full(m, k, np.uint8))

        # ---- trunk -------------------------------------------------------
        ys = np.arange(0.0, 3.15, 0.05)
        aa = np.arange(10) / 10.0 * 2 * np.pi
        YY, AA = np.meshgrid(ys, aa, indexing="ij")
        rr = 0.105 * (1 - 0.45 * YY / 3.1) * (1 + 0.06 * np.sin(AA * 3 + YY * 7))
        tp = np.stack([rr * np.cos(AA), YY, rr * np.sin(AA)], -1).reshape(-1, 3)
        tn = np.stack([np.cos(AA), np.full_like(AA, 0.15), np.sin(AA)], -1).reshape(-1, 3)
        streak = (0.75 + 0.35 * rng.random(len(tp))) * (0.85 + 0.2 * np.sin(AA.ravel() * 5))
        tc = np.array([0.30, 0.20, 0.12], np.float32) * streak[:, None]
        tao = np.where(YY.ravel() < 0.45, 0.95, 0.55)
        sec(tp, tn, tc, 0, tao, 0.12, 0.0, K_TRUNK)

        # ---- branches + needles ------------------------------------------
        bp_l, bc_l, ba_l, np_l, nd_l, nc_l, na_l = [], [], [], [], [], [], []
        layers = 17
        for i in range(layers):
            t = i / (layers - 1.0)
            y = TREE_BOT + t * TREE_SPAN
            R = BASE_R * (1 - t) ** 1.12 * (0.90 + 0.18 * rng.random()) + 0.06
            nb = int(9 - 4 * t) + int(rng.integers(0, 3))
            for j in range(nb):
                ang = 2 * np.pi * j / nb + 0.3 * rng.standard_normal() + i * 0.73
                droop = R * (0.16 + 0.14 * rng.random())
                nst = max(3, int(R / 0.05))
                s = np.linspace(0.10, 1.0, nst)
                r = 0.07 + (R - 0.07) * s
                yb = y + 0.06 - droop * s ** 1.7 + 0.02 * np.sin(9 * s + ang * 3)
                bx, bz = r * math.cos(ang), r * math.sin(ang)
                bp_l.append(np.stack([bx, yb, bz], -1))
                bc_l.append(np.array([0.16, 0.12, 0.07]) * (0.8 + 0.4 * s)[:, None])
                ba_l.append((0.3 + 0.7 * s ** 0.7) * (0.7 + 0.3 * t))

                k = max(3, int(round((6 + 2 * rng.random()) * quality * (1 - 0.25 * t))))
                aj = ang + 1.1 * (rng.random((nst, k)) - 0.5)
                dy = -0.30 + 0.80 * rng.random((nst, k))
                dx, dz = np.cos(aj), np.sin(aj)
                inv = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
                dx, dy, dz = dx * inv, dy * inv, dz * inv
                ln = (0.05 + 0.05 * rng.random((nst, k))) * (1 - 0.35 * t)
                np_l.append(np.stack([bx[:, None] + dx * ln * 0.6,
                                      yb[:, None] + dy * ln * 0.6,
                                      bz[:, None] + dz * ln * 0.6], -1).reshape(-1, 3))
                nd_l.append(np.stack([dx, dy, dz], -1).reshape(-1, 3))
                u = rng.random((nst, k))
                gc = 0.16 + 0.22 * (0.35 + 0.65 * s[:, None])
                cr = 0.04 + 0.09 * u
                cg = gc * (0.85 + 0.3 * u)
                cb = 0.05 + 0.07 * u
                spruce = rng.random((nst, k)) < 0.12
                cr = np.where(spruce, 0.09 + 0.05 * u, cr)
                cb = np.where(spruce, 0.16 + 0.06 * u, cb)
                dust = (dy > 0.30) & (s[:, None] > 0.5) & (rng.random((nst, k)) < 0.20)
                f = 0.55 + 0.3 * rng.random((nst, k))
                cr = np.where(dust, cr + (0.80 - cr) * f, cr)
                cg = np.where(dust, cg + (0.85 - cg) * f, cg)
                cb = np.where(dust, cb + (0.90 - cb) * f, cb)
                nc_l.append(np.stack([cr, cg, cb], -1).reshape(-1, 3))
                na_l.append(((0.30 + 0.70 * s[:, None] ** 0.65)
                             * (0.70 + 0.30 * t) * (0.9 + 0.2 * u)).ravel())

        BP = np.concatenate(bp_l); BC = np.concatenate(bc_l); BA = np.concatenate(ba_l)
        sec(BP, [0, 1, 0], BC, 0, BA, 0.0, 0.0, K_BRANCH)
        NP = np.concatenate(np_l); ND = np.concatenate(nd_l)
        NC = np.concatenate(nc_l); NA = np.concatenate(na_l)
        nn = unit(0.55 * unit(np.stack([NP[:, 0], np.zeros(len(NP)), NP[:, 2]], -1))
                  + 0.45 * ND + np.array([0, 0.30, 0]))
        sec(NP, nn, NC, ND, NA, 0.0, 0.0, K_NEEDLE)

        # ---- ornaments -----------------------------------------------------
        palette = [(0.85, 0.10, 0.12), (0.95, 0.72, 0.18),
                   (0.85, 0.88, 0.95), (0.15, 0.35, 0.85)]
        centers = []
        op, on, oc, osp = [], [], [], []
        nfib = 44
        ii = np.arange(nfib) + 0.5
        phi = np.arccos(1 - 2 * ii / nfib)
        th = np.pi * (1 + 5 ** 0.5) * ii
        sph = np.stack([np.sin(phi) * np.cos(th), np.cos(phi),
                        np.sin(phi) * np.sin(th)], -1)
        for i in range(26):
            for _ in range(60):
                t = 0.10 + 0.72 * rng.random()
                y = TREE_BOT + t * TREE_SPAN - 0.06
                a = rng.random() * 2 * np.pi
                r = float(cone_radius(y)) * 0.93
                c = np.array([r * math.cos(a), y, r * math.sin(a)])
                if all(np.linalg.norm(c - q) > 0.30 for q in centers):
                    centers.append(c)
                    break
            rad = 0.080 + 0.035 * rng.random()
            col = np.array(palette[i % 4]) * (0.9 + 0.2 * rng.random())
            sp = 1.10 if i % 4 in (1, 2) else 0.75
            op.append(c + rad * sph); on.append(sph)
            oc.append(np.tile(col, (nfib, 1))); osp.append(np.full(nfib, sp))
            op.append(c + np.array([[0, rad + 0.02, 0], [0, rad + 0.045, 0]]))
            on.append(np.tile([0, 1, 0], (2, 1)))
            oc.append(np.tile([0.9, 0.75, 0.3], (2, 1))); osp.append(np.full(2, 1.0))
        sec(np.concatenate(op), np.concatenate(on), np.concatenate(oc), 0,
            0.85, np.concatenate(osp), 0.02, K_ORN)

        # ---- string lights ---------------------------------------------------
        nl = 110
        s = np.linspace(0, 1, nl)
        ly = 0.55 + s * 2.40
        la = s * 5.5 * 2 * np.pi + 0.3
        lr = cone_radius(ly) + 0.015
        lp = np.stack([lr * np.cos(la), ly, lr * np.sin(la)], -1)
        sec(lp, [0, 1, 0], LIGHT_COL, 0, 1.0, 0.0, 0.0, K_LIGHT)
        self.light_phase = rng.random(nl) * 2 * np.pi
        self.light_freq = 0.5 + 1.8 * rng.random(nl)
        self.nlights = nl

        # ---- golden five-point star ------------------------------------------
        verts = []
        for k in range(10):
            a = math.pi / 2 + k * math.pi / 5
            rad = 0.24 if k % 2 == 0 else 0.10
            verts.append([rad * math.cos(a), rad * math.sin(a)])
        verts = np.array(verts, np.float32)
        sp_, sn_, sc_ = [], [], []
        for k in range(10):
            A, B = verts[k], verts[(k + 1) % 10]
            u, v = rng.random(13), rng.random(13)
            fold = u + v > 1
            u[fold], v[fold] = 1 - u[fold], 1 - v[fold]
            face = u[:, None] * A + v[:, None] * B
            for z, nz in ((0.024, 1), (-0.024, -1)):
                sp_.append(np.column_stack([face[:, 0], 3.36 + face[:, 1],
                                            np.full(13, z)]))
                sn_.append(np.tile([0, 0, nz], (13, 1)))
                sc_.append(np.tile([1.0, 0.78, 0.25], (13, 1)))
            e = B - A
            n2 = np.array([e[1], -e[0]])
            if np.dot(n2, (A + B) / 2) < 0:
                n2 = -n2
            n2 = n2 / max(np.linalg.norm(n2), 1e-6)
            for f in np.linspace(0, 1, 7):
                q = A + (B - A) * f
                sp_.append([[q[0], 3.36 + q[1], 0.0]])
                sn_.append([[n2[0], n2[1], 0.0]])
                sc_.append([[1.0, 0.82, 0.30]])
            for z in (-0.024, 0.024):
                q = (A + B) / 2
                sp_.append([[q[0], 3.36 + q[1], z]])
                sn_.append([[n2[0], n2[1], 0.0]])
                sc_.append([[0.95, 0.75, 0.25]])
        sec(np.concatenate(sp_), np.concatenate(sn_), np.concatenate(sc_), 0,
            1.0, 1.2, 0.30, K_STAR)

        self.ntree = sum(len(x) for x in P)

        # ---- snowy ground ------------------------------------------------------
        ng = 1500
        gr = 2.2 * np.sqrt(rng.random(ng))
        ga = rng.random(ng) * 2 * np.pi
        gp = np.stack([gr * np.cos(ga), 0.005 + 0.02 * rng.random(ng),
                       gr * np.sin(ga)], -1)
        gc = np.array([0.60, 0.64, 0.72]) * (0.85 + 0.3 * rng.random(ng))[:, None]
        sec(gp, [0, 1, 0], gc, 0, 1.0, 0.0, 0.0, K_GROUND)
        self.gwarm = np.exp(-gr / 0.8)

        # ---- distant sky stars ---------------------------------------------------
        ns = 80
        kp = np.stack([7 * (2 * rng.random(ns) - 1), 0.6 + 4.6 * rng.random(ns),
                       -7 + 3 * rng.random(ns)], -1)
        kc = np.array([0.55, 0.62, 0.80]) * (0.4 + 0.6 * rng.random(ns))[:, None]
        sec(kp, [0, 0, 1], kc, 0, 1.0, 0.0, 0.0, K_SKY)
        self.sky_phase = rng.random(ns) * 2 * np.pi
        self.sky_freq = 0.2 + 0.6 * rng.random(ns)

        # ---- falling snow ----------------------------------------------------------
        nsnow = 230 if snow_on else 0
        if nsnow:
            self.snow_x0 = 2.5 * (2 * rng.random(nsnow) - 1)
            self.snow_z0 = 2.5 * (2 * rng.random(nsnow) - 1)
            self.snow_y0 = 3.9 * rng.random(nsnow)
            self.snow_v = 0.22 + 0.50 * rng.random(nsnow)
            self.snow_f = 0.3 + 0.7 * rng.random(nsnow)
            self.snow_p = rng.random(nsnow) * 2 * np.pi
            wp = np.stack([self.snow_x0, self.snow_y0, self.snow_z0], -1)
            sec(wp, [0, 1, 0], [0.90, 0.93, 1.0], 0, 1.0, 0.0, 0.30, K_SNOW)

        # ---- pack ------------------------------------------------------------------
        self.P = np.concatenate(P).astype(np.float32)
        self.N = unit(np.concatenate(N))
        self.C = np.concatenate(C).astype(np.float32)
        self.D = np.concatenate(D).astype(np.float32)
        self.AO = np.concatenate(AO).astype(np.float32)
        self.SP = np.concatenate(SP).astype(np.float32)
        self.EM = np.concatenate(EM).astype(np.float32)
        self.K = np.concatenate(K)
        self.kind_idx = {k: np.where(self.K == k)[0] for k in range(9)}


# ---------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, scene, W, H, char_aspect, duration, speed):
        self.sc = scene
        self.W, self.H = W, H
        self.duration, self.speed = duration, speed
        self.fy = 1.40 * H
        self.fx = self.fy / char_aspect          # chars are ~2x tall as wide
        self.cx, self.cy = (W - 1) / 2.0, 0.545 * (H - 1)
        N = len(scene.P)
        self.Pw = scene.P.copy()
        self.Nw = scene.N.copy()
        self.shadow = np.ones(N, np.float32)
        self.specval = np.zeros(N, np.float32)
        self.cbuf = np.full(H * W, 32, np.uint8)
        self.kbuf = np.zeros(H * W, np.int32)
        self.ccache = {}
        self.wrap = np.isin(scene.K, [K_NEEDLE, K_BRANCH, K_GROUND])
        self.si = np.where(np.isin(scene.K, [K_ORN, K_STAR, K_TRUNK]))[0]
        self.shin = np.where(scene.K == K_ORN, 42.0,
                             np.where(scene.K == K_STAR, 24.0, 10.0)).astype(np.float32)
        self.orn_mask_si = scene.K[self.si] == K_ORN

        # precompute warm light spill: top-3 bulb influences per foliage point
        fol = np.where(scene.K <= K_ORN)[0]
        self.fol = fol
        bulbs = np.vstack([scene.P[scene.kind_idx[K_LIGHT]], STAR_C])
        bp = scene.P[fol]
        w = np.empty((len(fol), len(bulbs)), np.float32)
        for a in range(0, len(fol), 2048):
            b = min(a + 2048, len(fol))
            d2 = ((bp[a:b, None, :] - bulbs[None, :, :]) ** 2).sum(-1)
            w[a:b] = np.exp(-d2 / 0.25) * (d2 < 1.2)
        w[:, -1] *= 1.3                                   # star glow
        top = np.argpartition(-w, 2, axis=1)[:, :3]
        self.bi = top.astype(np.int32)
        self.bw = np.take_along_axis(w, top, 1) * 0.9
        self.bw[scene.K[fol] == K_ORN] *= 0.5
        self.update_shadow(np.array([0.6, 0.62, 0.5], np.float32))

    def update_shadow(self, L1):
        """Soft cast shadow of the cone onto the ground along the key light."""
        gi = self.sc.kind_idx[K_GROUND]
        gp = self.sc.P[gi]
        ss = np.linspace(0.25, 3.2, 10)[None, :, None]
        p = gp[:, None, :] + ss * L1[None, None, :]
        tt = (p[..., 1] - TREE_BOT) / TREE_SPAN
        rr = np.hypot(p[..., 0], p[..., 2])
        inside = (tt > 0) & (tt < 1) & (rr < BASE_R * np.clip(1 - tt, 0, 1) ** 1.12)
        self.shadow[gi] = 1.0 - 0.6 * inside.mean(1)

    def render(self, t, frame):
        sc = self.sc
        W, H = self.W, self.H
        ang = 2 * np.pi * (t * self.speed) / self.duration
        Rt = rot_y(ang)
        nt = sc.ntree
        self.Pw[:nt] = sc.P[:nt] @ Rt.T
        self.Nw[:nt] = sc.N[:nt] @ Rt.T

        # star pulse (scale about its center, which lies on the rotation axis)
        pulse = 0.5 + 0.5 * math.sin(2 * np.pi * t / 2.3)
        sti = sc.kind_idx[K_STAR]
        self.Pw[sti] = STAR_C + (self.Pw[sti] - STAR_C) * (1 + 0.05 * pulse)

        # snow fall (world frame, independent of tree rotation)
        sn = sc.kind_idx[K_SNOW]
        if len(sn):
            self.Pw[sn, 0] = sc.snow_x0 + 0.20 * np.sin(t * sc.snow_f + sc.snow_p)
            self.Pw[sn, 1] = 3.9 - np.mod(sc.snow_y0 + sc.snow_v * t, 3.9)
            self.Pw[sn, 2] = sc.snow_z0 + 0.14 * np.cos(t * sc.snow_f * 0.8 + sc.snow_p)

        # ---- dynamic lighting rig ------------------------------------------
        az = 0.9 + 0.25 * math.sin(0.21 * t)
        L1 = unit([math.cos(az), 0.62, math.sin(az)])
        ki = 1.02 + 0.10 * math.sin(0.31 * t + 1.0)
        KEY = np.array([1.00, 0.92, 0.78], np.float32) * ki
        L2 = unit([-0.55, 0.25, -0.50])
        FILL = np.array([0.30, 0.38, 0.55], np.float32) * 0.5
        AMB = np.array([0.16, 0.18, 0.24], np.float32)
        if frame % 6 == 0:
            self.update_shadow(L1)

        d1 = self.Nw @ L1
        d1w = np.where(self.wrap, np.clip(d1 * 0.5 + 0.5, 0, 1) ** 1.6,
                       np.clip(d1, 0, 1))
        d2 = np.clip(self.Nw @ L2, 0, 1)
        ao = sc.AO[:, None]
        light = (AMB * ao + FILL * d2[:, None] * (0.35 + 0.65 * ao)
                 + KEY * d1w[:, None] * (0.5 + 0.5 * ao) * self.shadow[:, None])
        col = sc.C * light + sc.C * sc.EM[:, None]

        # independent blinking bulbs + warm spill onto foliage
        b = 0.30 + 0.70 * (0.5 + 0.5 * np.sin(2 * np.pi * sc.light_freq * t
                                              + sc.light_phase)) ** 1.6
        b = np.clip(b * (0.9 + 0.15 * np.sin(6.3 * t + 2 * sc.light_phase)), 0.05, 1.2)
        bulbB = np.concatenate([b, [0.75 + 0.25 * pulse]]).astype(np.float32)
        sp = np.einsum("ij,ij->i", self.bw, bulbB[self.bi])
        col[self.fol] += sc.C[self.fol] * sp[:, None] * WARM
        gi = sc.kind_idx[K_GROUND]
        col[gi] += np.array([0.10, 0.055, 0.02]) * sc.gwarm[:, None]

        # Blinn-Phong specular + fresnel rim on ornaments / star / trunk
        si = self.si
        V = unit(CAM - self.Pw[si])
        nv = np.abs(np.einsum("ij,ij->i", self.Nw[si], V))
        Hh = unit(V + L1)
        nh = np.clip(np.einsum("ij,ij->i", self.Nw[si], Hh), 0, 1)
        specv = nh ** self.shin[si] * sc.SP[si] * ki
        self.specval[si] = specv
        col[si] += specv[:, None] * np.array([1.0, 0.96, 0.86])
        rim = (1 - nv) ** 3 * 0.16 * self.orn_mask_si
        col[si] += rim[:, None] * np.array([0.45, 0.55, 0.75])
        col[sti] += sc.C[sti] * (0.30 * pulse)

        # emitters
        li = sc.kind_idx[K_LIGHT]
        col[li] = LIGHT_COL * (0.22 + 1.05 * b)[:, None] + (b ** 4 * 0.30)[:, None]
        ki_sky = sc.kind_idx[K_SKY]
        tw = 0.5 + 0.5 * np.sin(2 * np.pi * sc.sky_freq * t + sc.sky_phase)
        col[ki_sky] = sc.C[ki_sky] * (0.2 + 0.8 * tw)[:, None]

        # depth fog + tonemap + gamma
        depth = CAM[2] - self.Pw[:, 2]
        fog = np.clip(1.16 - 0.07 * depth, 0.30, 1.0)
        col *= fog[:, None]
        col = col / (1 + 0.30 * col) * 1.28
        col = np.clip(col, 0, 1) ** 0.85
        lum = col @ LUMA

        # ---- ASCII character selection -------------------------------------
        ch = np.full(len(col), 32, np.uint8)
        for k, (ramp, thr) in RAMPS.items():
            idx = sc.kind_idx[k]
            codes = np.frombuffer(ramp.encode("ascii"), np.uint8)
            ch[idx] = codes[np.searchsorted(thr, lum[idx])]
        ni = sc.kind_idx[K_NEEDLE]
        Dw = sc.D[ni] @ Rt.T
        sx2, sy2 = 2.0 * Dw[:, 0], -Dw[:, 1]
        ax, ay = np.abs(sx2), np.abs(sy2)
        stroke = np.select([ax + ay < 0.10, ax > 2.0 * ay, ay > 2.0 * ax,
                            sx2 * sy2 > 0], [46, 45, 124, 92], default=47)
        ln_ = lum[ni]
        ch[ni] = np.where(ln_ < 0.085, 46, np.where(ln_ < 0.16, 44, stroke)).astype(np.uint8)
        ch[li] = np.select([b < 0.30, b < 0.55, b < 0.85], [46, 111, 79],
                           default=64).astype(np.uint8)
        ch[ki_sky] = np.where(tw > 0.88, 39, np.where(tw > 0.32, 46, 32)).astype(np.uint8)
        if len(sn):
            ds = depth[sn]
            ch[sn] = np.where((ds < 4.4) & (lum[sn] > 0.30), 42,
                              np.where(ds < 5.4, 43, 46)).astype(np.uint8)
        oi = sc.kind_idx[K_ORN]
        ch[oi] = np.where(self.specval[oi] > 0.55, 64, ch[oi])

        # ---- perspective projection + z-buffer splat -------------------------
        invd = 1.0 / np.maximum(depth, 0.05)
        sx = self.cx + self.fx * self.Pw[:, 0] * invd
        sy = self.cy - self.fy * (self.Pw[:, 1] - CAM[1]) * invd
        ci = (sx + 0.5).astype(np.int32)
        ri = (sy + 0.5).astype(np.int32)
        vis = (depth > 0.3) & (ci >= 0) & (ci < W) & (ri >= 0) & (ri < H) & (ch != 32)

        rgb = (col * 255).astype(np.uint8)
        rgb = (rgb // 6) * 6 + 3                     # quantize -> better RLE
        key = ((rgb[:, 0].astype(np.int32) << 16)
               | (rgb[:, 1].astype(np.int32) << 8) | rgb[:, 2])

        order = np.argsort(depth[vis])[::-1]         # far first, near wins
        cells = (ri[vis] * W + ci[vis])[order]
        self.cbuf.fill(32)
        self.cbuf[cells] = ch[vis][order]
        self.kbuf[cells] = key[vis][order]

        return self.build_frame()

    def build_frame(self):
        W, H = self.W, self.H
        c2 = self.cbuf.reshape(H, W)
        k2 = self.kbuf.reshape(H, W)
        cache = self.ccache
        out = ["\x1b[H\x1b[48;2;4;6;13m"]
        last = -1
        rows = []
        for r in range(H):
            rowc = c2[r].tolist()
            rowk = k2[r].tolist()
            parts = []
            run = 0
            for ch, k in zip(rowc, rowk):
                if ch == 32:
                    run += 1
                    continue
                if run:
                    parts.append(" " * run)
                    run = 0
                if k != last:
                    s = cache.get(k)
                    if s is None:
                        s = "\x1b[38;2;%d;%d;%dm" % (k >> 16, (k >> 8) & 255, k & 255)
                        cache[k] = s
                    parts.append(s)
                    last = k
                parts.append(CH[ch])
            rows.append("".join(parts) + "\x1b[K")
        out.append("\r\n".join(rows))
        out.append("\x1b[J\x1b[0m")
        return "".join(out)


# ---------------------------------------------------------------- terminal
def enable_vt_windows():
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if k.GetConsoleMode(h, ctypes.byref(mode)):
                k.SetConsoleMode(h, mode.value | 0x0004)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Rotating 3D ASCII Christmas tree")
    ap.add_argument("--cols", type=int, default=0, help="grid columns (0=auto)")
    ap.add_argument("--rows", type=int, default=0, help="grid rows (0=auto 16:9)")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--duration", type=float, default=30.0, help="seconds")
    ap.add_argument("--speed", type=float, default=1.0, help="rotation speed x")
    ap.add_argument("--quality", type=float, default=1.0, help="needle density x")
    ap.add_argument("--char-aspect", type=float, default=0.5, help="cell w/h")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-snow", action="store_true")
    args = ap.parse_args()

    ts = shutil.get_terminal_size((160, 45))
    W = args.cols if args.cols > 0 else min(ts.columns, 200)
    H = args.rows if args.rows > 0 else max(12, min(ts.lines - 1, int(W * 9 / 32)))
    W, H = max(60, W), max(14, H)

    print("Generating 3D geometry (%dx%d grid)..." % (W, H))
    rng = np.random.default_rng(args.seed)
    scene = Scene(rng, args.quality, not args.no_snow)
    r = Renderer(scene, W, H, args.char_aspect, args.duration, args.speed)
    npts = len(scene.P)
    nfr = int(round(args.duration * args.fps))

    enable_vt_windows()
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[2J\x1b[?25l\x1b[?7l")
    out.flush()
    t0 = time.perf_counter()
    shown = 0
    try:
        for f in range(nfr):
            frame = r.render(f / args.fps, f)
            out.write(frame)
            out.flush()
            shown += 1
            rem = t0 + (f + 1) / args.fps - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        out.flush()
    el = time.perf_counter() - t0
    print("Rendered %d frames / %d points in %.1fs (%.1f fps avg). Merry Christmas!"
          % (shown, npts, el, shown / max(el, 1e-6)))


if __name__ == "__main__":
    main()