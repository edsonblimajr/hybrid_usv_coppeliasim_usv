# Hybrid USV Path Planner combinando os algoritmos A* Bidirecional e DWA baseado nas COLREGs.
# Edson Barbosa Lima Júnior
# Robótica I

from __future__ import annotations

import argparse
import heapq
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient
except ImportError:
    RemoteAPIClient = None

Point = Tuple[int, int]
WorldPoint = Tuple[float, float]
TAU = 2.0 * math.pi

#
@dataclass
class Config:
    usv_path: str = "/usv"
    floor_path: str = "/Floor"
    goal_x: Optional[float] = None
    goal_y: Optional[float] = None
    goal_path: str = "/destino"
    resolution: float = 0.10          # metros/celula; Ajustável para a escala da cena
    obstacle_inflation: float = 0.05  # Margem usada para expandir os objetos da grade
    usv_radius: float = 0.1
    max_speed: float = 1.0            # artigo: 1.5 m/s; 
    max_yaw_rate: float = 0.3491      # Tabela 3 do artigo: +/- 0.3491 rad/s
    max_accel: float = 0.20           # Tabela 3 do artigo: 0.2 m/s^2
    max_yaw_accel: float = 0.8727     # Tabela 3 do artigo: 0.8727 rad/s^2
    speed_step: float = 0.10          # artigo: 0.02 m/s; 
    yaw_step: float = 0.0872665       # artigo: 0.0175 rad/s; 
    control_dt: float = 0.10
    prediction_horizon: float = 2.0   # artigo: 2.0 s
    prediction_dt: float = 0.20
    extraction_spacing: float = 1.0   # Espaçamento aproximado entre alvos locais extraídos da rota global.
    target_tolerance: float = 0.30
    goal_tolerance: float = 0.30
    safety_factor: float = 6.0        # artigo: R = 6 L
    # Tabela 5 do artigo: alpha=.05, beta=.2, gamma=.3, eta=.15, lambda=.2
    alpha: float = 0.05
    beta: float = 0.20
    gamma: float = 0.30
    eta: float = 0.15
    lam: float = 0.20
    max_steps: int = 20000
    realtime: bool = True
    draw_every: int = 10
    dynamic_paths: Tuple[str, ...] = ()  # Caminhos dos objetos dinâmicos
    heading_offset: float = math.pi  # 
    plot_file: str = "bidirectional_astar_result.png"
    save_trace: str = "usv_trace.csv"

# Converte um ângulo para o intervalo [-π, π).
def wrap_angle(a: float) -> float:
    return (a + math.pi) % TAU - math.pi

# Calcula a direção, em radianos, do ponto a até o ponto b
def angle_to(a: WorldPoint, b: WorldPoint) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])

# Calcula a distância euclidiana entre dois pontos do plano
def distance(a: WorldPoint, b: WorldPoint) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])

# O ambiente é convertido em uma grade de ocupação
class GridMap:
    """Grade de ocupação. (true) significa bloqueado; os índices da grade são (ix, iy)."""
    def __init__(self, xmin: float, xmax: float, ymin: float, ymax: float,
                 resolution: float, blocked: Optional[np.ndarray] = None):
        self.res = float(resolution)
        self.xmin, self.ymin = xmin, ymin
        self.nx = max(2, int(math.ceil((xmax - xmin) / self.res)) + 1)
        self.ny = max(2, int(math.ceil((ymax - ymin) / self.res)) + 1)
        self.blocked = (np.zeros((self.nx, self.ny), dtype=bool)
                        if blocked is None else blocked.copy())

    def world_to_grid(self, p: WorldPoint) -> Point:
        return (int(round((p[0] - self.xmin) / self.res)),
                int(round((p[1] - self.ymin) / self.res)))

    def grid_to_world(self, p: Point) -> WorldPoint:
        return (self.xmin + p[0] * self.res, self.ymin + p[1] * self.res)

    # Verifica se o índice está dentro dos limites da matriz
    def inside(self, p: Point) -> bool:
        return 0 <= p[0] < self.nx and 0 <= p[1] < self.ny

    def free(self, p: Point) -> bool:
        return self.inside(p) and not self.blocked[p[0], p[1]]

    def mark_disc(self, center: WorldPoint, radius: float):
        c = self.world_to_grid(center)
        n = int(math.ceil(radius / self.res))
        for ix in range(max(0, c[0]-n), min(self.nx, c[0]+n+1)):
            for iy in range(max(0, c[1]-n), min(self.ny, c[1]+n+1)):
                wx, wy = self.grid_to_world((ix, iy))
                if math.hypot(wx-center[0], wy-center[1]) <= radius:
                    self.blocked[ix, iy] = True

    def mark_polygon(self, polygon: Sequence[WorldPoint], inflation: float = 0.0):
        # Verificação de ponto em polígono aplicada aos centros das células, 
        # utilizando uma caixa delimitadora (bbox) expandida de forma conservadora.
        xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
        pad = inflation + self.res * 1.5
        ix0 = max(0, int((min(xs)-pad-self.xmin)/self.res))
        ix1 = min(self.nx-1, int((max(xs)+pad-self.xmin)/self.res)+1)
        iy0 = max(0, int((min(ys)-pad-self.ymin)/self.res))
        iy1 = min(self.ny-1, int((max(ys)+pad-self.ymin)/self.res)+1)
        def inside_poly(x, y):
            c = False
            j = len(polygon)-1
            for i in range(len(polygon)):
                xi, yi = polygon[i]; xj, yj = polygon[j]
                if ((yi > y) != (yj > y)) and (x < (xj-xi)*(y-yi)/(yj-yi+1e-15)+xi):
                    c = not c
                j = i
            return c
        # Expande o obstáculo testando a distância até cada aresta do polígono.
        def segdist(px, py, a, b):
            vx, vy = b[0]-a[0], b[1]-a[1]
            d = vx*vx + vy*vy
            t = 0.0 if d == 0 else max(0.0, min(1.0, ((px-a[0])*vx+(py-a[1])*vy)/d))
            return math.hypot(px-(a[0]+t*vx), py-(a[1]+t*vy))
        for ix in range(ix0, ix1+1):
            for iy in range(iy0, iy1+1):
                x, y = self.grid_to_world((ix, iy))
                if inside_poly(x, y) or (inflation > 0 and
                    min(segdist(x, y, polygon[k], polygon[(k+1) % len(polygon)])
                        for k in range(len(polygon))) <= inflation):
                    self.blocked[ix, iy] = True

# Define os oito movimentos possíveis a partir de uma célula
NEIGHBOURS = [(-1,-1,math.sqrt(2)), (-1,0,1), (-1,1,math.sqrt(2)),
              (0,-1,1), (0,1,1),
              (1,-1,math.sqrt(2)), (1,0,1), (1,1,math.sqrt(2))]


@dataclass
class AStarResult:
    path: List[Point]
    forward_seen: set
    backward_seen: set
    meeting: Point
    cost: float
    elapsed: float


def bidirectional_astar(grid: GridMap, start: Point, goal: Point) -> AStarResult:
    """A* bidirecional com mapas de predecessores independentes e um limite para o melhor ponto de encontro."""
    t0 = time.perf_counter()
    if not grid.free(start) or not grid.free(goal):
        raise ValueError(f"Start/goal blocked or outside map: start={start}, goal={goal}")
    if start == goal:
        return AStarResult([start], {start}, {goal}, start, 0.0, 0.0)

    def h(a, b): return math.hypot(a[0]-b[0], a[1]-b[1])
    g_f, g_b = {start: 0.0}, {goal: 0.0}
    par_f, par_b = {}, {}
    qf, qb = [(h(start, goal), 0.0, start)], [(h(goal, start), 0.0, goal)]
    closed_f, closed_b = set(), set()
    best, meet = float("inf"), None

    def clean(q, costs):
        while q and (q[0][2] not in costs or abs(q[0][1]-costs[q[0][2]]) > 1e-10):
            heapq.heappop(q)

    def expand(q, own_g, own_par, own_closed, other_g, forward):
        nonlocal best, meet
        clean(q, own_g)
        if not q: return
        _, gc, cur = heapq.heappop(q)
        if cur in own_closed: return
        own_closed.add(cur)
        if cur in other_g and gc + other_g[cur] < best:
            best, meet = gc + other_g[cur], cur
        for dx, dy, step in NEIGHBOURS:
            nb = (cur[0]+dx, cur[1]+dy)
            if not grid.free(nb): continue
            # Não cortar na diagonal através do canto de um obstáculo.
            if dx and dy and (not grid.free((cur[0]+dx,cur[1])) or
                              not grid.free((cur[0],cur[1]+dy))):
                continue
            ng = gc + step
            if ng + 1e-12 < own_g.get(nb, float("inf")):
                own_g[nb], own_par[nb] = ng, cur
                heuristic = h(nb, goal if forward else start)
                heapq.heappush(q, (ng+heuristic, ng, nb))
                if nb in other_g and ng + other_g[nb] < best:
                    best, meet = ng + other_g[nb], nb

    while qf and qb:
        clean(qf, g_f); clean(qb, g_b)
        if not qf or not qb: break
        # Teste de parada com limite inferior no A*; ambas as heurísticas são euclidianas.
        if meet is not None:
            # Limite inferior bidirecional válido: o menor g ainda não definido em cada lado.
            # Os dois f-mínimos de A* não podem ser simplesmente somados (isso contaria h duas vezes).
            min_gf = min((v for node, v in g_f.items() if node not in closed_f),
                         default=float("inf"))
            min_gb = min((v for node, v in g_b.items() if node not in closed_b),
                         default=float("inf"))
            if min_gf + min_gb >= best:
                break
        if qf[0][0] <= qb[0][0]:
            expand(qf, g_f, par_f, closed_f, g_b, True)
        else:
            expand(qb, g_b, par_b, closed_b, g_f, False)

    if meet is None:
        raise RuntimeError("Bidirectional A*: não foi encontrado caminho. "
                           "Verifique objetivo, limites e inflação dos obstáculos.")

    left = [meet]
    while left[-1] != start:
        left.append(par_f[left[-1]])
    left.reverse()
    right = []
    cur = meet
    while cur != goal:
        cur = par_b[cur]
        right.append(cur)
    path = left + right
    return AStarResult(path, closed_f, closed_b, meet, best, time.perf_counter()-t0)


def simplify_path(path: Sequence[Point]) -> List[Point]:
    if len(path) <= 2: return list(path)
    out = [path[0]]
    old = (path[1][0]-path[0][0], path[1][1]-path[0][1])
    for i in range(2, len(path)):
        new = (path[i][0]-path[i-1][0], path[i][1]-path[i-1][1])
        if new != old:
            out.append(path[i-1])
        old = new
    out.append(path[-1])
    return out


def extraction_points(path_world: Sequence[WorldPoint], spacing: float) -> List[WorldPoint]:
    if len(path_world) <= 1: return list(path_world)
    out = [path_world[0]]
    for a, b in zip(path_world[:-1], path_world[1:]):
        d = distance(a, b)
        n = max(1, int(math.ceil(d / max(spacing, 1e-3))))
        for k in range(1, n+1):
            p = (a[0] + (b[0]-a[0])*k/n, a[1] + (b[1]-a[1])*k/n)
            if distance(out[-1], p) > 1e-6: out.append(p)
    return out


def plot_global(grid: GridMap, result: AStarResult, start: Point, goal: Point,
                filename: str):
    fig, ax = plt.subplots(figsize=(10, 8), dpi=160)
    
    ax.imshow(grid.blocked.T, origin="lower", cmap="Greys",
              extent=[grid.xmin, grid.xmin+grid.nx*grid.res,
                      grid.ymin, grid.ymin+grid.ny*grid.res],
              interpolation="nearest", alpha=0.95, aspect="equal")
    if result.forward_seen:
        pts = np.array([grid.grid_to_world(p) for p in result.forward_seen])
        ax.scatter(pts[:,0], pts[:,1], s=5, c="#2776c8", alpha=.38,
                   label="Forward search")
    if result.backward_seen:
        pts = np.array([grid.grid_to_world(p) for p in result.backward_seen])
        ax.scatter(pts[:,0], pts[:,1], s=5, c="#e5b72f", alpha=.48,
                   label="Backward search")
    path = np.array([grid.grid_to_world(p) for p in result.path])
    ax.plot(path[:,0], path[:,1], "r-", lw=2.6, label="Bidirectional A* path")
    ax.scatter(*grid.grid_to_world(start), marker="o", s=75, c="lime",
               edgecolors="black", zorder=5, label="Start")
    ax.scatter(*grid.grid_to_world(goal), marker="*", s=150, c="red",
               edgecolors="black", zorder=5, label="Goal")
    ax.scatter(*grid.grid_to_world(result.meeting), marker="D", s=42,
               c="white", edgecolors="black", zorder=5, label="Meeting node")
    ax.set_title("Bidirectional A* — global path planning")
    ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)")
    ax.grid(alpha=.15); ax.legend(loc="best", fontsize=8)
    fig.tight_layout(); fig.savefig(filename); plt.close(fig)


def segment_distance(p, a, b):
    vx, vy = b[0]-a[0], b[1]-a[1]
    d = vx*vx+vy*vy
    t = 0 if d < 1e-12 else max(0, min(1, ((p[0]-a[0])*vx+(p[1]-a[1])*vy)/d))
    return distance(p, (a[0]+t*vx, a[1]+t*vy))


def closest_path_distance(p, path):
    if len(path) < 2: return distance(p, path[0])
    return min(segment_distance(p, a, b) for a,b in zip(path[:-1], path[1:]))


def encounter_bearing(usv: WorldPoint, psi: float, other: WorldPoint) -> float:
    return (math.atan2(other[1]-usv[1], other[0]-usv[0]) - psi) % TAU


def colregs_reward(psi: float, yaw_rate: float, own: WorldPoint,
                   target_vessels: Sequence[Tuple[WorldPoint, WorldPoint]]) -> float:
    """Recompensa positiva para a direção de curva preferida no artigo. 
       Cada embarcação dinâmica é definida por (posição, velocidade). 
       Apenas setores de encontro frontal ou cruzamento são modelados explicitamente, conforme o artigo.
    """
    reward = 0.0
    for pos, vel in target_vessels:
        rel = (pos[0]-own[0], pos[1]-own[1])
        d = math.hypot(*rel)
        if d < 1e-6: continue
        bearing = encounter_bearing(own, psi, pos)
        # Risco aproximado de colisão com base na velocidade de aproximação e no CPA.
        own_v = (math.cos(psi), math.sin(psi))
        rel_v = (vel[0]-own_v[0]*0.5, vel[1]-own_v[1]*0.5)
        rv2 = rel_v[0]**2 + rel_v[1]**2
        tcpa = max(0.0, min(30.0, -(rel[0]*rel_v[0]+rel[1]*rel_v[1])/(rv2+1e-9)))
        dcpa = math.hypot(rel[0]+rel_v[0]*tcpa, rel[1]+rel_v[1]*tcpa)
        if d > 8.0 or dcpa > 1.0: continue
        deg = math.degrees(bearing)
        if deg <= 15 or deg >= 345:       # head-on: turn to starboard (negative r)
            reward += max(0.0, -yaw_rate)
        elif 15 < deg <= 112.5:           # vessel on starboard: give way, starboard
            reward += max(0.0, -yaw_rate)
        elif 247.5 <= deg < 345:          # vessel on port: turn to port
            reward += max(0.0, yaw_rate)
    return reward


@dataclass
class DWAState:
    x: float
    y: float
    psi: float
    u: float = 0.0
    r: float = 0.0


class ImprovedDWA:
    def __init__(self, cfg: Config, grid: GridMap, global_path: Sequence[WorldPoint]):
        self.c, self.grid, self.path = cfg, grid, list(global_path)

    def _simulate(self, s: DWAState, u: float, r: float):
        pts = []
        x, y, psi = s.x, s.y, s.psi
        n = max(1, int(math.ceil(self.c.prediction_horizon/self.c.prediction_dt)))
        dt = self.c.prediction_horizon/n
        for _ in range(n):
            psi = wrap_angle(psi + r*dt)
            x += u*math.cos(psi)*dt
            y += u*math.sin(psi)*dt
            pts.append((x,y))
        return pts, psi

    def choose(self, s: DWAState, target: WorldPoint,
               dynamic: Sequence[Tuple[WorldPoint, WorldPoint]] = ()):
        c = self.c
        u0 = max(0.0, s.u-c.max_accel*c.control_dt)
        u1 = min(c.max_speed, s.u+c.max_accel*c.control_dt)
        r0 = max(-c.max_yaw_rate, s.r-c.max_yaw_accel*c.control_dt)
        r1 = min(c.max_yaw_rate, s.r+c.max_yaw_accel*c.control_dt)
        def samples(lo, hi, step):
            # Always include both dynamic-window boundaries. np.arange alone
            # can omit hi when the window is narrower than one sampling step.
            values = list(np.arange(lo, hi+1e-10, max(step, .01)))
            values.extend([lo, hi])
            return np.unique(np.asarray(values, dtype=float))
        us = samples(u0, u1, c.speed_step)
        rs = samples(r0, r1, c.yaw_step)
        candidates = []
        for u in us:
            for r in rs:
                traj, endpsi = self._simulate(s, float(u), float(r))
                # Hard collision test at every predicted point; braking-distance limit.
                clearances = []
                collision = False
                for p in traj:
                    gp = self.grid.world_to_grid(p)
                    if not self.grid.free(gp):
                        collision = True; break
                    # clearance to occupied cells around point, in a local window
                    gi, gj = gp
                    rad = int(math.ceil((c.usv_radius+c.obstacle_inflation)/self.grid.res))
                    for ix in range(max(0,gi-rad),min(self.grid.nx,gi+rad+1),2):
                        for iy in range(max(0,gj-rad),min(self.grid.ny,gj+rad+1),2):
                            if self.grid.blocked[ix,iy]:
                                op = self.grid.grid_to_world((ix,iy))
                                clearances.append(distance(p,op))
                if collision: continue
                dmin = min(clearances) if clearances else 100.0
                braking = (u*u)/(2*max(c.max_accel,1e-4))
                if dmin < braking + c.usv_radius: continue
                # Dynamic vessel predicted positions and closest separation.
                dyn_clear = 100.0
                dyn_collision = False
                for k,p in enumerate(traj):
                    t = (k+1)*c.prediction_horizon/len(traj)
                    for op, ov in dynamic:
                        q = (op[0]+ov[0]*t, op[1]+ov[1]*t)
                        sep = distance(p,q)
                        dyn_clear = min(dyn_clear,sep)
                        if sep < 2*c.usv_radius+c.obstacle_inflation:
                            dyn_collision = True
                if dyn_collision: continue
                end = traj[-1]
                desired = angle_to(end, target)
                head_err = abs(wrap_angle(desired-endpsi))
                head_score = (math.pi-head_err)/math.pi
                vel_score = u/max(c.max_speed,1e-6)
                # Article Dist(u,r): high if d0 > R; zero if d0 <= R.
                safe_radius = max(c.safety_factor*2*c.usv_radius,
                                  c.usv_radius+c.obstacle_inflation)
                dist_score = 1.0 if min(dmin,dyn_clear) > safe_radius else 0.0
                # COLREGs Eq. (17): signed turn reward for detected encounter sector.
                colreg = colregs_reward(s.psi, float(r), (s.x,s.y), dynamic)
                colreg_score = min(1.0, colreg/max(c.max_yaw_rate,1e-6))
                # Eq. (18): inverse distance to the global extraction point/path.
                path_d = closest_path_distance(end, self.path)
                path_score = 1.0/(path_d+0.05)
                # Normalize per candidate set after scoring below.
                candidates.append((float(u),float(r),traj,
                                   (head_score,dist_score,vel_score,colreg_score,path_score)))
        if not candidates:
            # Emergency stop if no admissible sampled trajectory.
            return 0.0, 0.0, [(s.x,s.y)]
        vals = np.array([cnd[3] for cnd in candidates], dtype=float)
        mins, maxs = vals.min(axis=0), vals.max(axis=0)
        norm = (vals-mins)/(maxs-mins+1e-9)
        weights = np.array([c.alpha,c.beta,c.gamma,c.eta,c.lam])
        scores = norm @ weights
        best = int(np.argmax(scores))
        return candidates[best][0], candidates[best][1], candidates[best][2]


class CoppeliaAdapter:
    def resolve_scene_object(self, requested_path, description):
        """Resolve an object by full path or by its alias in the loaded scene."""
        try:
            return self.sim.getObject(requested_path)
        except Exception as direct_error:
            wanted = str(requested_path).strip("/").split("/")[-1].casefold()
            found = []
            aliases = []
            try:
                handles = self.sim.getObjectsInTree(
                    self.sim.handle_scene, self.sim.handle_all, 0
                )
            except Exception as tree_error:
                raise RuntimeError(
                    f"Não foi possível localizar {description} '{requested_path}'. "
                    f"getObject falhou: {direct_error}; leitura da árvore falhou: {tree_error}"
                ) from tree_error

            for handle in handles:
                names = []
                for options in (1, 0):
                    try:
                        alias = self.sim.getObjectAlias(handle, options)
                        if alias and alias not in names:
                            names.append(str(alias))
                    except Exception:
                        pass
                aliases.extend(names)
                for alias in names:
                    normalized = alias.strip("/").split("/")[-1].casefold()
                    if normalized == wanted:
                        found.append(handle)
                        break

            if len(found) == 1:
                print(f"[cena] {description} '{requested_path}' resolvido pelo alias.")
                return found[0]
            if len(found) > 1:
                raise RuntimeError(
                    f"Há mais de um objeto com alias '{wanted}'. "
                    f"Use um caminho completo e único. Correspondências: {found}"
                ) from direct_error

            unique_aliases = sorted(set(aliases), key=str.casefold)
            preview = ", ".join(unique_aliases[:100]) or "(nenhum alias lido)"
            raise RuntimeError(
                f"Objeto {description} '{requested_path}' não encontrado na cena. "
                f"Aliases disponíveis (até 100): {preview}. "
                f"Confira o alias no Scene hierarchy ou execute com --usv/--floor/"
                f"--destination usando o alias correto."
            ) from direct_error

    def __init__(self, cfg: Config, client=None):
        if client is None:
            if RemoteAPIClient is None:
                raise RuntimeError("Instale coppeliasim-zmqremoteapi-client: pip install coppeliasim-zmqremoteapi-client")
            client = RemoteAPIClient()
        self.client = client
        self.sim = client.require("sim")
        self.cfg = cfg
        self.usv = self.resolve_scene_object(cfg.usv_path, "USV")
        self.floor = self.resolve_scene_object(cfg.floor_path, "piso")
        self.destination = None
        if cfg.goal_x is None or cfg.goal_y is None:
            self.destination = self.resolve_scene_object(cfg.goal_path, "destino")
        self.static_handles = []
        self.dynamic_handles = []
        # Exclude the floor hierarchy (the floor and its decorative children)
        # and the USV hierarchy from obstacle extraction.
        excluded = {self.usv, self.floor}
        if self.destination is not None:
            excluded.add(self.destination)
        for root in (self.usv, self.floor):
            try:
                excluded.update(self.sim.getObjectsInTree(root, self.sim.handle_all, 0))
            except Exception:
                pass
        for h in self.sim.getObjectsInTree(self.sim.handle_scene, self.sim.handle_all, 0):
            try:
                alias = self.sim.getObjectAlias(h, 1)
                if h in excluded: continue
                if any(alias == p or alias.endswith("/"+p.strip("/")) for p in cfg.dynamic_paths):
                    self.dynamic_handles.append(h)
                elif self.sim.getObjectType(h) == self.sim.object_shape_type:
                    self.static_handles.append(h)
            except Exception:
                continue

    def position(self, h):
        p = self.sim.getObjectPosition(h, self.sim.handle_world)
        return float(p[0]), float(p[1]), float(p[2])

    def orientation(self, h):
        e = self.sim.getObjectOrientation(h, self.sim.handle_world)
        return float(e[0]), float(e[1]), float(e[2])

    def bbox(self, h):
        # CoppeliaSim object bounding-box float parameters are local coordinates.
        names = ["objbbox_min_x","objbbox_max_x","objbbox_min_y","objbbox_max_y"]
        vals = []
        for n in names:
            key = getattr(self.sim, "shapeintparam_respondable", None)
            # getObjectFloatParam uses sim.objfloatparam_objbbox_* constants.
            param = getattr(self.sim, "objfloatparam_"+n)
            vals.append(float(self.sim.getObjectFloatParam(h,param)))
        return vals

    def shape_polygon(self, h):
        x,y,_ = self.position(h)
        _,_,yaw = self.orientation(h)
        xmin,xmax,ymin,ymax = self.bbox(h)
        ca,sa = math.cos(yaw), math.sin(yaw)
        corners=[]
        for lx,ly in [(xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)]:
            corners.append((x+ca*lx-sa*ly,y+sa*lx+ca*ly))
        return corners

    def scene_grid(self):
        fx,fy,_ = self.position(self.floor)
        xmin,xmax,ymin,ymax = self.bbox(self.floor)
        # Floor bbox is local; transform its four corners using floor yaw.
        yaw = self.orientation(self.floor)[2]
        ca,sa=math.cos(yaw),math.sin(yaw)
        corners=[]
        for lx,ly in [(xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)]:
            corners.append((fx+ca*lx-sa*ly,fy+sa*lx+ca*ly))
        wx=[p[0] for p in corners]; wy=[p[1] for p in corners]
        # A small margin keeps the grid inside the floor footprint.
        margin=max(self.cfg.obstacle_inflation, self.cfg.resolution*2)
        grid=GridMap(min(wx)+margin,max(wx)-margin,min(wy)+margin,max(wy)-margin,
                     self.cfg.resolution)
        for h in self.static_handles:
            try:
                grid.mark_polygon(self.shape_polygon(h), self.cfg.obstacle_inflation)
            except Exception as e:
                print(f"[aviso] não foi possível rasterizar handle {h}: {e}")
        return grid

    def read_dynamic(self):
        out=[]
        for h in self.dynamic_handles:
            p=self.position(h)
            # Estimate target-vessel velocity from previous sample if available.
            prev=getattr(self,"_dyn_prev",{}).get(h,p)
            vel=((p[0]-prev[0])/max(self.cfg.control_dt,1e-3),
                 (p[1]-prev[1])/max(self.cfg.control_dt,1e-3))
            out.append(((p[0],p[1]),vel))
            if not hasattr(self,"_dyn_prev"): self._dyn_prev={}
            self._dyn_prev[h]=p
        return out

    def set_pose(self, x, y, psi):
        """Apply pose; psi is course heading, not necessarily the model's local yaw."""
        current=self.sim.getObjectPosition(self.usv,self.sim.handle_world)
        self.sim.setObjectPosition(self.usv,self.sim.handle_world,[x,y,current[2]])
        ori=self.sim.getObjectOrientation(self.usv,self.sim.handle_world)
        visual_yaw=wrap_angle(psi-self.cfg.heading_offset)
        self.sim.setObjectOrientation(
            self.usv,self.sim.handle_world,[ori[0],ori[1],visual_yaw]
        )

    def start(self):
        if not self.sim.getSimulationState():
            self.sim.startSimulation()

    def stop(self):
        try: self.sim.stopSimulation()
        except Exception: pass


def run(cfg: Config):
    adapter=CoppeliaAdapter(cfg)
    sim=adapter.sim
    try:
        sim.startSimulation()
    except Exception:
        # It may already be running; the remote API still permits pose updates.
        pass
    try:
        grid=adapter.scene_grid()
        p=adapter.position(adapter.usv)
        ori=adapter.orientation(adapter.usv)
        start_world=(p[0],p[1])
        if cfg.goal_x is None or cfg.goal_y is None:
            # The destination is read directly from the scene object /destino.
            dp=adapter.position(adapter.destination)
            goal_world=(dp[0],dp[1])
            print(f"[destino] objeto {cfg.goal_path}: X={dp[0]:.3f}, Y={dp[1]:.3f}")
        else:
            goal_world=(cfg.goal_x,cfg.goal_y)
        start=grid.world_to_grid(start_world); goal=grid.world_to_grid(goal_world)
        # Ensure exact start/goal cells are not rejected by raster inflation.
        grid.blocked[start[0],start[1]]=False
        grid.blocked[goal[0],goal[1]]=False
        astar=bidirectional_astar(grid,start,goal)
        grid_path=[grid.grid_to_world(p) for p in astar.path]
        sparse=[grid.grid_to_world(p) for p in simplify_path(astar.path)]
        refs=extraction_points(sparse,cfg.extraction_spacing)
        plot_global(grid,astar,start,goal,cfg.plot_file)
        print(f"[A*] caminho: {len(astar.path)} células; custo={astar.cost*grid.res:.3f} m; "
              f"tempo={astar.elapsed:.4f} s; gráfico={cfg.plot_file}")
        print(f"[A*] buscas exploraram {len(astar.forward_seen)} nós (frente) e "
              f"{len(astar.backward_seen)} (trás).")
        dwa=ImprovedDWA(cfg,grid,grid_path)
        # Convert model visual yaw into the direction the bow actually faces.
        initial_course=wrap_angle(ori[2]+cfg.heading_offset)
        state=DWAState(start_world[0],start_world[1],initial_course)
        trace=[(state.x,state.y,state.psi,0.0,0.0)]
        ref_i=1 if len(refs)>1 else 0
        for step in range(cfg.max_steps):
            if distance((state.x,state.y),goal_world)<=cfg.goal_tolerance:
                print("[OK] USV chegou ao destino.")
                break
            while ref_i < len(refs)-1 and distance((state.x,state.y),refs[ref_i]) < cfg.target_tolerance:
                ref_i+=1
            target=refs[ref_i] if refs else goal_world
            dynamic=adapter.read_dynamic()
            u,r,pred=dwa.choose(state,target,dynamic)
            dt=cfg.control_dt
            # Kinematic 3-DOF planar model (v=0): xdot=u cos(psi), ydot=u sin(psi), psidot=r.
            psi=wrap_angle(state.psi+r*dt)
            x=state.x+u*math.cos(psi)*dt
            y=state.y+u*math.sin(psi)*dt
            gp=grid.world_to_grid((x,y))
            if not grid.free(gp):
                state.u=0.0; state.r=0.0
                print("[segurança] passo bloqueado; USV parado.")
                break
            adapter.set_pose(x,y,psi)
            state=DWAState(x,y,psi,u,r)
            trace.append((x,y,psi,u,r))
            if cfg.realtime:
                time.sleep(dt)
            if step % max(1,cfg.draw_every*10)==0:
                print(f"[sim] passo={step:5d} pos=({x:.2f},{y:.2f}) "
                      f"u={u:.2f} r={r:.2f} ref={ref_i+1}/{len(refs)}")
        else:
            print("[aviso] limite de passos atingido.")
        np.savetxt(cfg.save_trace,np.asarray(trace),delimiter=",",
                   header="x,y,psi,u,r",comments="")
        print(f"[trace] {cfg.save_trace} ({len(trace)} amostras)")
        # Add executed local track to a second figure for diagnostic.
        fig,ax=plt.subplots(figsize=(9,7),dpi=140)
        ax.imshow(grid.blocked.T,origin="lower",cmap="Greys",
                  extent=[grid.xmin,grid.xmin+grid.nx*grid.res,
                          grid.ymin,grid.ymin+grid.ny*grid.res],alpha=.9)
        gp=np.asarray(grid_path); tr=np.asarray([(v[0],v[1]) for v in trace])
        ax.plot(gp[:,0],gp[:,1],"b--",lw=1.5,label="Global A*")
        ax.plot(tr[:,0],tr[:,1],"r-",lw=2,label="USV executed (DWA)")
        ax.scatter(*start_world,c="lime",edgecolors="black",s=60,label="Start")
        ax.scatter(*goal_world,c="red",marker="*",s=130,label="Goal")
        ax.set_aspect("equal"); ax.set_xlabel("World X (m)"); ax.set_ylabel("World Y (m)")
        ax.set_title("Hybrid path planning — CoppeliaSim")
        ax.legend(); ax.grid(alpha=.15); fig.tight_layout()
        fig.savefig("hybrid_usv_execution.png"); plt.close(fig)
    finally:
        # Leave simulation running by default so the user can inspect the final pose.
        pass


def parse_args():
    p=argparse.ArgumentParser(description="Hybrid Bidirectional A* + COLREGs-DWA for CoppeliaSim")
    p.add_argument("--goal",nargs=2,type=float,default=None,metavar=("X","Y"),
                   help="objetivo opcional em coordenadas X,Y; se omitido, usa o objeto --destination")
    p.add_argument("--destination",default="/destino",
                   help="alias/caminho do objeto de destino na cena (padrão: /destino)")
    p.add_argument("--usv",default="/usv")
    p.add_argument("--floor",default="/Floor")
    p.add_argument("--resolution",type=float,default=.10)
    p.add_argument("--inflation",type=float,default=.28)
    p.add_argument("--max-speed",type=float,default=1.0)
    p.add_argument("--heading-offset-deg",type=float,default=180.0,
                   help="offset between model yaw and bow direction (default: 180)")
    p.add_argument("--no-realtime",action="store_true")
    p.add_argument("--dynamic",action="append",default=[],
                   help="alias/path de embarcação dinâmica; pode repetir")
    p.add_argument("--plot",default="bidirectional_astar_result.png")
    p.add_argument("--steps",type=int,default=20000)
    a=p.parse_args()
    goal_x,goal_y=(a.goal if a.goal is not None else (None,None))
    return Config(usv_path=a.usv,floor_path=a.floor,goal_x=goal_x,goal_y=goal_y,goal_path=a.destination,
                  resolution=a.resolution,obstacle_inflation=a.inflation,
                  max_speed=a.max_speed,realtime=not a.no_realtime,
                  dynamic_paths=tuple(a.dynamic),
                  heading_offset=math.radians(a.heading_offset_deg),
                  plot_file=a.plot,max_steps=a.steps)


if __name__=="__main__":
    try:
        run(parse_args())
    except Exception as exc:
        print(f"[ERRO] {exc}",file=sys.stderr)
        raise
