"""Exact MuJoCo collision queries and C++ `mujoco.mj_jac` linearized contact Jacobians.

Respects all `<contact><exclude>` pairs, simplified collision hulls, table/supports,
hand-object, self-collision, and inter-hand collision directly from the task's `scene.xml`.
Uses a dedicated query MjModel with `geom_margin = 0.5 * activation_m` so MuJoCo broadphase
and narrowphase actually report near-contacts inside the activation zone (`0 <= d < activation_m`)
with exact signed distances `c.dist` BEFORE penetration occurs.
Treats thin table slabs as upward half-spaces so robot links can never be pushed through
the bottom face of the table.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from lean_retarget.robot_model import BatchedRobotKinematics
from lean_retarget.task_io import TaskBundle


@dataclass
class ContactRecord:
    dist: float
    pos: np.ndarray
    normal: np.ndarray
    body1: int
    body2: int
    is_hand_obj: bool


class CollisionChecker:
    """Exact collision detector with fast C++ MuJoCo contact normal Jacobians."""

    def __init__(self, bundle: TaskBundle, fk: BatchedRobotKinematics, num_workers: int = 8) -> None:
        self.bundle = bundle
        self.fk = fk
        self.model = bundle.model
        self.data = mujoco.MjData(self.model)
        # Dedicated query model with positive geom_margin so mj_collision reports near-contacts
        # inside `activation_m` with exact signed distances c.dist (margin1 + margin2 = activation_m).
        self.query_model = mujoco.MjModel.from_xml_path(str(bundle.scene_xml_path))
        self._query_activation_m = -1.0
        self._set_query_activation(0.006)
        self.query_data = mujoco.MjData(self.query_model)
        self.num_workers = max(1, int(num_workers))

        self.robot_bodies = set(fk.fk_bodies)
        self.object_bodies = {int(p.body_id) for p in bundle.parts.values() if p.body_id >= 0}
        self._jacp1 = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacp2 = np.zeros((3, self.model.nv), dtype=np.float64)

        # Map robot body -> hand side for distinguishing inter-hand vs intra-hand self-collision
        self.robot_body_side: dict[int, str] = {}
        for bid in self.robot_bodies:
            bname = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            if bname.startswith("left_"):
                self.robot_body_side[bid] = "left"
            elif bname.startswith("right_"):
                self.robot_body_side[bid] = "right"
            else:
                self.robot_body_side[bid] = "other"

        # Active collision geoms on robot bodies (for analytic under-table half-space check)
        self.robot_coll_geoms: list[tuple[int, int]] = []
        for gid in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[gid])
            if bid in self.robot_bodies and (
                int(self.model.geom_contype[gid]) != 0 or int(self.model.geom_conaffinity[gid]) != 0
            ):
                self.robot_coll_geoms.append((gid, bid))

        # Record thin table/support collision geoms (oriented boxes & cylinders, including HOT3D support_*)
        self.table_geom_thickness: dict[int, float] = {}
        self.table_box_footprints: list[tuple[int, float, float, float]] = []
        self.table_cyl_footprints: list[tuple[int, float, float]] = []
        self.table_footprint_map: dict[int, tuple[str, tuple[float, ...]]] = {}
        for gid in range(self.model.ngeom):
            if int(self.model.geom_contype[gid]) == 0 and int(self.model.geom_conaffinity[gid]) == 0:
                continue
            gname = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            bname = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])) or "").lower()
            is_table_like = (
                "table" in gname or "floor" in gname or gname.startswith("support_")
                or "table" in bname or bname.startswith("support_")
            )
            if is_table_like:
                gtype = int(self.model.geom_type[gid])
                if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                    hx, hy, hz = (
                        float(self.model.geom_size[gid, 0]),
                        float(self.model.geom_size[gid, 1]),
                        float(self.model.geom_size[gid, 2]),
                    )
                    self.table_geom_thickness[gid] = 2.0 * hz
                    self.table_box_footprints.append((gid, hx, hy, hz))
                    self.table_footprint_map[gid] = ("box", (hx, hy, hz))
                elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                    rad, hz = float(self.model.geom_size[gid, 0]), float(self.model.geom_size[gid, 1])
                    self.table_geom_thickness[gid] = 2.0 * hz
                    self.table_cyl_footprints.append((gid, rad, hz))
                    self.table_footprint_map[gid] = ("cyl", (rad, hz))

    def _set_query_activation(self, activation_m: float) -> None:
        act = max(float(activation_m), 0.0)
        if abs(act - self._query_activation_m) > 1e-9:
            self.query_model.geom_margin[:] = 0.5 * act
            if self.query_model.npair > 0:
                self.query_model.pair_margin[:] = act
            self._query_activation_m = act

    def _is_relevant_pair(self, b1: int, b2: int, include_hand_obj: bool) -> tuple[bool, bool]:
        r1 = b1 in self.robot_bodies
        r2 = b2 in self.robot_bodies
        if not (r1 or r2):
            return False, False
        o1 = b1 in self.object_bodies
        o2 = b2 in self.object_bodies
        is_ho = (r1 and o2) or (r2 and o1)
        if is_ho and not include_hand_obj:
            return False, True
        return True, is_ho

    def _pair_priority(self, b1: int, b2: int) -> int:
        """Priority 0: hand-object, table, or inter-hand; Priority 1: intra-hand self-collision."""
        if b1 in self.robot_bodies and b2 in self.robot_bodies:
            if self.robot_body_side.get(b1) == self.robot_body_side.get(b2):
                return 1
        return 0

    def _point_in_table_xy(self, data: mujoco.MjData, tgid: int, pt_w: np.ndarray) -> bool:
        info = self.table_footprint_map.get(tgid)
        if info is None:
            return True
        kind, dims = info
        rel_w = pt_w - data.geom_xpos[tgid]
        R = data.geom_xmat[tgid].reshape(3, 3)
        rel_l = R.T @ rel_w
        if kind == "box":
            hx, hy, _ = dims
            return abs(float(rel_l[0])) <= hx + 1e-4 and abs(float(rel_l[1])) <= hy + 1e-4
        rad, _ = dims
        return float(rel_l[0] * rel_l[0] + rel_l[1] * rel_l[1]) <= (rad + 1e-4) ** 2

    def _fix_table_contact(
        self, g1: int, g2: int, b1: int, b2: int, d: float, n: np.ndarray,
        data: mujoco.MjData | None = None, pos: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Flip genuine bottom-face table contacts UPWARD (+z), never misclassifying side-edge clearances."""
        if g1 in self.table_geom_thickness and b2 in self.robot_bodies:
            if n[2] < -0.5 and (data is None or pos is None or self._point_in_table_xy(data, g1, pos)):
                thick = self.table_geom_thickness[g1]
                d = -(thick + d)
                n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        elif g2 in self.table_geom_thickness and b1 in self.robot_bodies:
            if n[2] > 0.5 and (data is None or pos is None or self._point_in_table_xy(data, g2, pos)):
                thick = self.table_geom_thickness[g2]
                d = -(thick + d)
                n = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return d, n

    def _under_table_penetrations(self, data: mujoco.MjData) -> list[tuple[float, int, np.ndarray]]:
        """Analytic half-space check catching robot collision geom centers below oriented box/cylinder tables."""
        out: list[tuple[float, int, np.ndarray]] = []
        if not self.table_box_footprints and not self.table_cyl_footprints:
            return out
        for tgid, hx, hy, hz in self.table_box_footprints:
            tpos = data.geom_xpos[tgid]
            R = data.geom_xmat[tgid].reshape(3, 3)
            for rgid, rbid in self.robot_coll_geoms:
                gpos = data.geom_xpos[rgid]
                rel_l = R.T @ (gpos - tpos)
                zl = float(rel_l[2])
                if zl < hz and zl > hz - 0.50:
                    if abs(float(rel_l[0])) <= hx and abs(float(rel_l[1])) <= hy:
                        out.append((zl - hz, rbid, gpos.copy()))
        for tgid, rad, hz in self.table_cyl_footprints:
            tpos = data.geom_xpos[tgid]
            R = data.geom_xmat[tgid].reshape(3, 3)
            r2 = rad * rad
            for rgid, rbid in self.robot_coll_geoms:
                gpos = data.geom_xpos[rgid]
                rel_l = R.T @ (gpos - tpos)
                zl = float(rel_l[2])
                if zl < hz and zl > hz - 0.50:
                    if float(rel_l[0] * rel_l[0] + rel_l[1] * rel_l[1]) <= r2:
                        out.append((zl - hz, rbid, gpos.copy()))
        return out

    def _query_constraints_numpy(
        self,
        data: mujoco.MjData,
        jacp1: np.ndarray,
        jacp2: np.ndarray,
        full_qpos: np.ndarray,
        activation_m: float,
        margin_m: float,
        include_hand_obj: bool,
        max_contacts: int,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        self._set_query_activation(activation_m)
        qmodel = self.query_model
        data.qpos[:] = full_qpos
        mujoco.mj_kinematics(qmodel, data)
        mujoco.mj_comPos(qmodel, data)
        mujoco.mj_collision(qmodel, data)

        # Keep up to 4 spatially distinct contacts (>= 5mm apart) per (geom1, geom2) pair to preserve flat manifolds
        per_pair: dict[tuple[int, int], list[tuple[int, float, int, int, np.ndarray, np.ndarray]]] = {}
        max_pen = 0.0
        for i in range(int(data.ncon)):
            c = data.contact[i]
            d = float(c.dist)
            if d >= activation_m:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            b1 = int(qmodel.geom_bodyid[g1])
            b2 = int(qmodel.geom_bodyid[g2])
            keep, _ = self._is_relevant_pair(b1, b2, include_hand_obj)
            if not keep:
                continue
            n = c.frame[:3].copy()
            d, n = self._fix_table_contact(g1, g2, b1, b2, d, n, data=data, pos=c.pos)
            if d < 0.0 and -d > max_pen:
                max_pen = -d
            prio = self._pair_priority(b1, b2)
            pos_c = c.pos.copy()
            pkey = (g1, g2) if g1 <= g2 else (g2, g1)
            bucket = per_pair.setdefault(pkey, [])
            merged = False
            for idx_b, prev in enumerate(bucket):
                if float(np.linalg.norm(pos_c - prev[4])) < 0.005:
                    if d < prev[1]:
                        bucket[idx_b] = (prio, d, b1, b2, pos_c, n)
                    merged = True
                    break
            if not merged:
                if len(bucket) < 4:
                    bucket.append((prio, d, b1, b2, pos_c, n))
                else:
                    worst_i = max(range(len(bucket)), key=lambda k: bucket[k][1])
                    if d < bucket[worst_i][1]:
                        bucket[worst_i] = (prio, d, b1, b2, pos_c, n)

        selected: list[tuple[int, float, int, int, np.ndarray, np.ndarray]] = []
        for bucket in per_pair.values():
            selected.extend(bucket)

        # Analytic under-table constraints (priority 0)
        for d_ut, rbid, gpos in self._under_table_penetrations(data):
            if -d_ut > max_pen:
                max_pen = -d_ut
            selected.append((0, d_ut, -1, rbid, gpos, np.array([0.0, 0.0, 1.0], dtype=np.float64)))

        if not selected:
            return (
                np.zeros((0, self.fk.n_v), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                max_pen,
            )

        if len(selected) > max_contacts:
            # Always keep hand-object / table / inter-hand (prio 0) BEFORE intra-hand self-collisions (prio 1)!
            selected.sort(key=lambda item: (item[0], item[1]))
            selected = selected[:max_contacts]

        rv_idx = self.bundle.robot_qvel_indices
        rows = np.empty((len(selected), self.fk.n_v), dtype=np.float32)
        rhs = np.empty((len(selected),), dtype=np.float32)
        cnt = 0
        for _prio, d, b1, b2, pos, n in selected:
            n_norm = float(np.linalg.norm(n))
            if n_norm < 1e-12:
                continue
            n = n / n_norm
            row_full = np.zeros(self.fk.n_v, dtype=np.float64)
            if b2 in self.robot_bodies:
                mujoco.mj_jac(qmodel, data, jacp2, None, pos, b2)
                row_full += n @ jacp2[:, rv_idx]
            if b1 in self.robot_bodies:
                mujoco.mj_jac(qmodel, data, jacp1, None, pos, b1)
                row_full -= n @ jacp1[:, rv_idx]
            if float(np.linalg.norm(row_full)) < 1e-8:
                continue
            rows[cnt] = row_full.astype(np.float32)
            rhs[cnt] = float(margin_m - d)
            cnt += 1

        return rows[:cnt], rhs[:cnt], max_pen

    def max_penetration(self, full_qpos: np.ndarray, include_hand_obj: bool = True) -> float:
        self.data.qpos[:] = full_qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        max_pen = 0.0
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            keep, _ = self._is_relevant_pair(b1, b2, include_hand_obj)
            if keep:
                d, _ = self._fix_table_contact(g1, g2, b1, b2, float(c.dist), c.frame[:3].copy(), data=self.data, pos=c.pos)
                if d < 0.0 and -d > max_pen:
                    max_pen = -d
        for d_ut, _, _ in self._under_table_penetrations(self.data):
            if -d_ut > max_pen:
                max_pen = -d_ut
        return max_pen

    def max_penetration_trajectory(
        self,
        robot_q_seq: np.ndarray,
        obj_qpos_seq: np.ndarray,
        include_hand_obj: bool = True,
    ) -> np.ndarray:
        T = robot_q_seq.shape[0]
        rq_idx = self.bundle.robot_qpos_indices
        pens = np.zeros(T, dtype=np.float64)

        def eval_chunk(t_range: range) -> list[tuple[int, float]]:
            d = mujoco.MjData(self.model)
            full = np.empty(self.model.nq, dtype=np.float64)
            out = []
            for t in t_range:
                full[:] = obj_qpos_seq[t]
                full[rq_idx] = robot_q_seq[t]
                d.qpos[:] = full
                mujoco.mj_kinematics(self.model, d)
                mujoco.mj_collision(self.model, d)
                mp = 0.0
                for i in range(int(d.ncon)):
                    c = d.contact[i]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    b1 = int(self.model.geom_bodyid[g1])
                    b2 = int(self.model.geom_bodyid[g2])
                    keep, _ = self._is_relevant_pair(b1, b2, include_hand_obj)
                    if keep:
                        cd, _ = self._fix_table_contact(g1, g2, b1, b2, float(c.dist), c.frame[:3].copy(), data=d, pos=c.pos)
                        if cd < 0.0 and -cd > mp:
                            mp = -cd
                for d_ut, _, _ in self._under_table_penetrations(d):
                    if -d_ut > mp:
                        mp = -d_ut
                out.append((t, mp))
            return out

        if T >= 64 and self.num_workers > 1:
            step = max(1, (T + self.num_workers - 1) // self.num_workers)
            chunks = [range(i, min(i + step, T)) for i in range(0, T, step)]
            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                for res in ex.map(eval_chunk, chunks):
                    for t, mp in res:
                        pens[t] = mp
        else:
            for t, mp in eval_chunk(range(T)):
                pens[t] = mp
        return pens

    def contact_constraints_tensor(
        self,
        robot_q: torch.Tensor,
        obj_qpos: np.ndarray,
        activation_m: float = 0.006,
        margin_m: float = 0.0005,
        include_hand_obj: bool = True,
        max_contacts: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        full = obj_qpos.copy()
        full[self.bundle.robot_qpos_indices] = robot_q.detach().cpu().numpy()
        rows, rhs, max_pen = self._query_constraints_numpy(
            self.query_data, self._jacp1, self._jacp2, full, activation_m, margin_m, include_hand_obj, max_contacts
        )
        return (
            torch.from_numpy(rows).to(device=self.fk.device, dtype=torch.float32),
            torch.from_numpy(rhs).to(device=self.fk.device, dtype=torch.float32),
            max_pen,
        )

    def contact_constraints_trajectory(
        self,
        robot_q_seq: np.ndarray,
        obj_qpos_seq: np.ndarray,
        activation_m: float = 0.006,
        margin_m: float = 0.0005,
        include_hand_obj: bool = True,
        max_contacts: int = 256,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        self._set_query_activation(activation_m)
        T = robot_q_seq.shape[0]
        rq_idx = self.bundle.robot_qpos_indices
        results: list[tuple[np.ndarray, np.ndarray] | None] = [None] * T

        def worker(t_range: range) -> list[tuple[int, np.ndarray, np.ndarray]]:
            d = mujoco.MjData(self.query_model)
            j1 = np.zeros((3, self.query_model.nv), dtype=np.float64)
            j2 = np.zeros((3, self.query_model.nv), dtype=np.float64)
            full = np.empty(self.query_model.nq, dtype=np.float64)
            out = []
            for t in t_range:
                full[:] = obj_qpos_seq[t]
                full[rq_idx] = robot_q_seq[t]
                rows, rhs, _ = self._query_constraints_numpy(
                    d, j1, j2, full, activation_m, margin_m, include_hand_obj, max_contacts
                )
                out.append((t, rows, rhs))
            return out

        step = max(1, (T + self.num_workers - 1) // self.num_workers)
        chunks = [range(i, min(i + step, T)) for i in range(0, T, step)]
        if self.num_workers > 1 and T >= 32:
            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                for chunk_res in ex.map(worker, chunks):
                    for t, r, b in chunk_res:
                        results[t] = (r, b)
        else:
            for t, r, b in worker(range(T)):
                results[t] = (r, b)

        dev = self.fk.device
        return [
            (torch.from_numpy(r).to(device=dev, dtype=torch.float32), torch.from_numpy(b).to(device=dev, dtype=torch.float32))
            for (r, b) in results
        ]
