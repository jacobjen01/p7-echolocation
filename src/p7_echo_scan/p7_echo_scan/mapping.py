#Occupancy grid from echo scans, no ROS. Each cell holds the log-odds of being occupied.
#A ray clears the cells it passes through and marks the cell it ends in, weighted by sigma (sure hits count more).
#Directions with no report (inf: nothing OR unsure) change nothing: the scan cannot tell the two apart.
#Why it helps: when the robot moves or turns, leakage and ghosts move with it and get cleared by later rays,
#real walls stay put in the room and keep collecting hits.
import numpy as np

L_FREE = -0.4  #log-odds per scan for a cell a ray passes through
L_MIN, L_MAX = -2.0, 3.5  #clamp, so the map can still change its mind
SUB_RAYS = 3  #rays per 5.625 deg beam: 4 m away a beam is ~0.4 m wide


def hit_logodds(sigma_m):
    #sure hit (sigma 0.05 m) -> p 0.85, unsure (0.5 m) -> p 0.55
    p = np.clip(0.9 - 0.7 * sigma_m, 0.55, 0.85)
    return np.log(p / (1 - p))


class EchoGrid:

    def __init__(self, size_m=20.0, resolution_m=0.05):
        self.res = resolution_m
        self.n = round(size_m / resolution_m)
        self.x0 = self.y0 = -size_m / 2  #grid corner in odom (centred on the odom origin; echo_map moves it to the first pose)
        self.logodds = np.zeros((self.n, self.n), np.float32)  #[row = y, column = x]
        self.seen = np.zeros((self.n, self.n), bool)
        self.l_free, self.l_max = L_FREE, L_MAX  #echo_map parameters free_logodds, max_logodds

    def cells(self, x, y):
        #-> flat cell index of each point, and whether it is on the grid
        col = np.floor((x - self.x0) / self.res).astype(int)
        row = np.floor((y - self.y0) / self.res).astype(int)
        ok = (col >= 0) & (col < self.n) & (row >= 0) & (row < self.n)
        return row * self.n + col, ok

    def add_scan(self, x0, y0, yaw, angles, ranges, sigma, range_min):
        #Pose of the scan frame in the map (m, rad); per beam: angle (rad, scan frame), range (m, inf = none), sigma (m)
        hit = np.isfinite(ranges)
        if not hit.any():
            return
        width = angles[1] - angles[0]
        sub = (np.arange(SUB_RAYS) + 0.5) / SUB_RAYS * width - width / 2
        a = (angles[hit][:, None] + sub).ravel() + yaw
        r = np.repeat(ranges[hit], SUB_RAYS)
        s = np.repeat(sigma[hit], SUB_RAYS)
        #free: from range_min to just before the hit (sigma or two cells short of it)
        d = np.arange(range_min, r.max(), self.res / 2)
        free = d[None, :] < (r - np.maximum(s, 2 * self.res))[:, None]  #(rays, steps)
        fx = x0 + d[None, :] * np.cos(a)[:, None]
        fy = y0 + d[None, :] * np.sin(a)[:, None]
        free_cells, ok = self.cells(fx[free], fy[free])
        hit_cells, hok = self.cells(x0 + r * np.cos(a), y0 + r * np.sin(a))
        hit_cells, l_hit = hit_cells[hok], hit_logodds(s[hok])
        free_cells = np.setdiff1d(free_cells[ok], hit_cells)  #once per scan; a hit wins over a pass in the same scan
        flat = self.logodds.ravel()
        flat[free_cells] += self.l_free
        order = np.argsort(-l_hit)  #several rays in one cell: the surest counts, once
        cells, first = np.unique(hit_cells[order], return_index=True)
        flat[cells] += l_hit[order][first]
        np.clip(self.logodds, L_MIN, self.l_max, out=self.logodds)
        self.seen.ravel()[free_cells] = True
        self.seen.ravel()[cells] = True

    def occupancy(self):
        #-> int8 grid of the seen rectangle only (0-100 = probability occupied, -1 = never seen, nav_msgs/OccupancyGrid
        #convention) and its first row and column: the message grows with the explored area, not the reserved one
        rows, cols = np.flatnonzero(self.seen.any(axis=1)), np.flatnonzero(self.seen.any(axis=0))
        if len(rows) == 0:
            return np.full((1, 1), -1, np.int8), 0, 0
        box = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        p = 100 / (1 + np.exp(-self.logodds[box]))
        return np.where(self.seen[box], np.round(p), -1).astype(np.int8), rows[0], cols[0]
