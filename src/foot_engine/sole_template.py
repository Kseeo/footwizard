"""발바닥 방향을 표준 발 템플릿 정합으로 고른다(사람 선택 없이).

흐름:
    1. `align.find_sole_direction_candidates()`가 접점 수 기준 후보 방향들을 뽑는다.
       (접점 수는 후보를 모으는 데만 쓴다 -- 1등이 자주 옆면 평면을 고르기 때문.)
    2. 후보마다 그 방향으로 세운 뒤, 템플릿 점군(완성된 발 여러 개에서 만든
       정규화 점군)을 크기·회전·위치를 맞춰 가며 겹쳐 본다(ICP 유사 정합).
    3. 정합 오차가 가장 작은 후보를 발바닥으로 보고, 정합된 템플릿의 아래 방향을
       최종 방향으로 쓴다. 좌우 거울상 템플릿도 함께 시도한다.
    4. 1등과 다른 방향 후보 대비 오차 비율로 확신도를 매긴다. 확신이 높으면
       사람 확인 없이 쓰고, 낮으면 후보를 사람에게 보여준다.

템플릿은 `scripts/build_sole_templates.py`로 만든다(길이 1, 발가락 +X, 발바닥 Y=0,
몸통 위쪽 Y>0 -- 발목 위 점은 자세 차이가 커서 뺐다).

검증(작업 폴더의 사람 선택 기록 105개 스캔, 각 스캔은 자기 템플릿 제외): 1등 적중
접점 수 단독 68% -> 템플릿 정합 93%. 확신도 기준 통과 97개 중 오답 1개(36도).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .align import find_sole_direction_candidates
from .geometry import pca_axes

#: 기본 템플릿 파일(패키지 안에 같이 둔다).
DEFAULT_TEMPLATES_PATH = Path(__file__).resolve().parent / "assets" / "sole_templates.npz"

#: 확신도 기준 1: 최선 정합 오차(발 길이 대비)가 이 값 미만이어야 한다.
AUTO_MAX_RELATIVE_ERROR = 0.016
#: 확신도 기준 2: 다른 방향 후보 대비 오차 비율이 이 값 이상이어야 한다.
AUTO_MIN_MARGIN = 1.3

#: 정합 오차를 잴 때 가까운 쪽 이 비율만 쓴다(바깥쪽 배경 점 무시).
_KEEP_FRACTION = 0.85
#: 각 후보에서 거친 정합 점수가 좋은 템플릿 몇 개만 정밀 정합할지.
_REFINE_TOP = 3
#: 2등 후보 판정에서 "다른 방향"으로 볼 최소 각도(도).
_DISTINCT_DEG = 40.0


@dataclass(slots=True)
class SoleTemplates:
    """정규화된 발 템플릿 묶음."""

    names: list[str]
    points: np.ndarray  #: (n_templates, n_pts, 3), 길이 1 기준, 발가락 +X, 발바닥 Y=0.

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TEMPLATES_PATH) -> "SoleTemplates":
        with np.load(path, allow_pickle=False) as z:
            return cls(names=[str(n) for n in z["names"]], points=z["points"].astype(np.float64))


@dataclass(slots=True)
class SoleChoice:
    """`choose_sole_direction()`의 결과."""

    direction: np.ndarray  #: 발바닥(아래) 방향 단위벡터.
    confident: bool  #: 사람 확인 없이 써도 되는지.
    relative_error: float  #: 최선 정합 오차 / 발 길이(작을수록 좋음).
    margin: float  #: 다른 방향 후보 중 최선 오차 / 최선 오차(클수록 확신).
    template: str  #: 가장 잘 맞은 템플릿 이름(거울상은 "~" 접미사).
    candidate_index: int  #: `find_sole_direction_candidates()` 순서 기준 후보 번호.


def _trimmed_mean(distances: np.ndarray, keep: float = _KEEP_FRACTION) -> float:
    k = max(int(len(distances) * keep), 1)
    return float(np.sort(distances)[:k].mean())


def _umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """dst ~ s * src @ R.T + t 를 least-squares로 맞춘다(반사 제외)."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    sc, dc = src - ms, dst - md
    U, S, Vt = np.linalg.svd(dc.T @ sc / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (sc ** 2).sum(axis=1).mean())
    return s, R, md - s * ms @ R.T


def _candidate_frame(Q: np.ndarray, down: np.ndarray, length0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """후보 방향으로 세운 뒤 바닥 근처 띠의 발자국으로 길이축·길이·원점을 잡는다.

    Returns: (up, x_axis, origin, length) -- up은 발바닥 반대(몸통 쪽) 단위벡터.
    """
    up = -down / np.linalg.norm(down)
    y = Q @ up
    y0 = float(np.percentile(y, 0.5))
    e1 = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.3:
        e1 = np.cross(up, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    length = length0
    for _ in range(3):
        m = (y - y0) < 0.15 * length
        uv = np.stack([Q[m] @ e1, Q[m] @ e2], axis=1)
        c2 = uv.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((uv - c2).T))
        a = v[:, 1]
        b = np.array([-a[1], a[0]])
        ta, tb = (uv - c2) @ a, (uv - c2) @ b
        lo, hi = np.percentile(ta, [1, 99])
        blo, bhi = np.percentile(tb, [2, 98])
        length = max(float(hi - lo), 1e-9)
    center2 = c2 + a * (lo + hi) / 2 + b * (blo + bhi) / 2
    x_axis = a[0] * e1 + a[1] * e2
    origin = center2[0] * e1 + center2[1] * e2 + y0 * up
    return up, x_axis, origin, length


def _fit(tree: cKDTree, Q: np.ndarray, T: np.ndarray, s: float, R: np.ndarray, t: np.ndarray,
         iters: int = 12, keep: float = 0.8) -> tuple[float, float, np.ndarray, np.ndarray]:
    """템플릿 T를 스캔 점군 Q에 맞춘다. Returns: (상대 오차, s, R, t)."""
    for _ in range(iters):
        X = s * T @ R.T + t
        dist, idx = tree.query(X)
        m = dist <= np.quantile(dist, keep)
        s, R, t = _umeyama(T[m], Q[idx[m]])
    dist, _ = tree.query(s * T @ R.T + t)
    return _trimmed_mean(dist) / s, s, R, t


def _mirrored(T: np.ndarray) -> np.ndarray:
    return T * np.array([1.0, 1.0, -1.0])


def choose_sole_direction(
    points: np.ndarray,
    *,
    templates: SoleTemplates | None = None,
    k: int = 10,
    exclude: tuple[str, ...] = (),
) -> SoleChoice:
    """발 크롭의 표면 점들(N, 3)에서 발바닥 방향을 템플릿 정합으로 고른다.

    Args:
        points: 발 표면 샘플 점(크롭 메쉬와 같은 좌표계). 중심은 내부에서 맞춘다.
        templates: 템플릿 묶음. 없으면 패키지 기본 파일을 읽는다.
        k: 접점 수 기준으로 뽑을 후보 개수.
        exclude: 이 이름의 템플릿은 쓰지 않는다(평가 때 자기 자신을 빼기 위함).

    Returns:
        `SoleChoice`. `confident`가 False면 사람에게 후보를 보여주는 것이 안전하다.
    """
    if templates is None:
        templates = SoleTemplates.load()
    Q = np.asarray(points, dtype=np.float64)
    Q = Q - Q.mean(axis=0)
    axes = pca_axes(Q)
    length0 = float(np.ptp(Q @ axes[:, 0]))
    cands = find_sole_direction_candidates(Q, axes[:, 0], k=k)
    tree = cKDTree(Q)

    keep_idx = [i for i, n in enumerate(templates.names) if n not in exclude]
    temps: list[tuple[str, np.ndarray]] = []
    for i in keep_idx:
        T = templates.points[i]
        temps.append((templates.names[i], T))
        temps.append((templates.names[i] + "~", _mirrored(T)))

    results: list[tuple[float, np.ndarray, str, int]] = []  # (오차, 아래 방향, 이름, 후보 번호)
    for ci, cand in enumerate(cands):
        up, x_axis, origin, length = _candidate_frame(Q, cand.direction, length0)
        coarse: list[tuple[float, float, np.ndarray, str, np.ndarray]] = []
        for sx in (1.0, -1.0):
            x = x_axis * sx
            R0 = np.stack([x, up, np.cross(x, up)], axis=1)
            for name, T in temps:
                dist, _ = tree.query(length * T @ R0.T + origin)
                coarse.append((_trimmed_mean(dist) / length, sx, T, name, R0))
        coarse.sort(key=lambda r: r[0])
        best_fit: tuple[float, np.ndarray, str] | None = None
        for _, _, T, name, R0 in coarse[:_REFINE_TOP]:
            err, _, R, _ = _fit(tree, Q, T, length, R0, origin)
            if best_fit is None or err < best_fit[0]:
                best_fit = (err, R, name)
        if best_fit is None:  # 템플릿이 하나도 없으면 이 후보는 건너뛴다
            continue
        err, R, name = best_fit
        results.append((err, -R[:, 1], name, ci))
    if not results:
        raise ValueError("발 템플릿이 없어 발바닥 방향을 정할 수 없습니다")

    results.sort(key=lambda r: r[0])
    best_err, best_down, best_name, best_ci = results[0]
    best_down = best_down / np.linalg.norm(best_down)

    other = [r[0] for r in results[1:] if np.degrees(np.arccos(np.clip(r[1] @ best_down, -1, 1))) > _DISTINCT_DEG]
    margin = float(min(other) / best_err) if other and best_err > 0 else 9.9
    confident = best_err < AUTO_MAX_RELATIVE_ERROR and margin >= AUTO_MIN_MARGIN
    return SoleChoice(
        direction=best_down, confident=confident, relative_error=float(best_err),
        margin=margin, template=best_name, candidate_index=int(best_ci),
    )
