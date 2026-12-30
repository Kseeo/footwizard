"""색/텍스처가 있는 메쉬(GLB 등)에서 다중 가상 시점 렌더 + 피부 분할 투표로
발을 자동으로 크롭한다.

- crop.py/branch_cut.py/locate.py는 색 없는 STL 전제라 이 신호를 못 씀
  (skin_mask.py의 MediaPipe 피부 분할은 색 의존). 텍스처 입력에서는 그
  모델을 재사용 -- 가상 카메라 여러 곳에서 렌더 후 정점별 "피부로 보인
  횟수"를 투표(multi-view semantic fusion), 사진/카메라 포즈 불필요.
- 투표는 2단계(coarse-to-fine)다: 스캔 전체를 도는 1차 투표는 발 위치만
  찾고, 그 주변만 잘라 화면에 꽉 차게 다시 찍은 2차 투표로 최종 판정한다.
  분할 모델 입력이 256x256이라, 방 전체가 찍힌 스캔에서는 1차 화면의 발이
  십수 픽셀 폭밖에 안 돼 그림자진 발목/뒷꿈치가 통째로 빠지기 때문
  (`extract_by_skin_vote()` 참고).
- 한계: glTF/GLB는 UV 이음매에서 정점이 복제돼(같은 3D 위치, 다른 UV) 위상
  인접이 끊김 -- merge_vertices(merge_tex=True)로 합쳐야 위상 기반 후처리
  (keep_largest_component 등)가 정상 동작(_weld_uv_seams() 참고).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
import trimesh
from scipy.spatial import cKDTree

from .crop import _remove_vertices
from .skin_mask import load_skin_segmenter, skin_only_mask

#: 렌더 한 장을 이 방향들(90도 단위)로 돌려 피부를 판정하고 합친다. 가상 카메라는
#: 발을 온갖 각도로 찍는데 분할 모델은 똑바로 선 사람만 잘 알아봐서, 한 방향으로만
#: 보면 발의 한쪽 면 전체가 "옷"으로 투표돼 크롭에서 사라진다.
SKIN_ROTATIONS = (0, 1, 2, 3)
#: 위 방향들 중 피부로 봐야 하는 최소 개수. 1이면 피부색 천/나무 의자까지 딸려오고,
#: 2면 발은 거의 그대로 살면서 그런 배경은 대부분 빠진다.
SKIN_MIN_AGREE = 2


def load_textured_mesh(path) -> trimesh.Trimesh:
    """Scene(멀티 지오메트리)이든 단일 메쉬든 텍스처를 보존한 채 하나의 Trimesh로 합친다."""
    scene = trimesh.load(path)
    if isinstance(scene, trimesh.Scene):
        return trimesh.util.concatenate(list(scene.geometry.values()))
    return scene


def _camera_transform_on_sphere(center: np.ndarray, radius: float, index: int, n_views: int) -> np.ndarray:
    """구면 위에 골든각으로 고르게 뿌린 `index`번째 카메라의 world 변환(4x4)을 만든다."""
    golden = np.pi * (3 - np.sqrt(5))
    t = index / max(n_views - 1, 1)
    z = 1 - 2 * t
    r_xy = np.sqrt(max(0.0, 1 - z * z))
    theta = golden * index
    cam_dir = np.array([r_xy * np.cos(theta), r_xy * np.sin(theta), z])
    cam_pos = center + cam_dir * radius

    forward = center - cam_pos
    forward /= np.linalg.norm(forward)
    up_guess = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, up_guess)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    transform = np.eye(4)
    transform[:3, 0] = right
    transform[:3, 1] = up
    transform[:3, 2] = -forward  # trimesh 카메라 규약: -Z를 바라봄
    transform[:3, 3] = cam_pos
    return transform


def _draw_once(window) -> None:
    import pyglet

    pyglet.clock.tick()
    window.switch_to()
    window.dispatch_events()
    window.dispatch_event("on_draw")
    window.flip()


def _decode_png(png: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


def _render_views(
    mesh: trimesh.Trimesh,
    cam_transforms: list[np.ndarray],
    resolution: tuple[int, int],
) -> tuple[list[np.ndarray | None], np.ndarray]:
    """카메라 변환마다 한 장씩 렌더한다. Returns: (BGR 이미지 목록, 카메라 K).

    렌더에 실패한 뷰는 None. 창 하나를 띄워 카메라만 옮겨가며 찍는다 --
    `scene.save_image()`는 부를 때마다 창을 새로 만들고 텍스처를 다시 올려서
    뷰당 1초 넘게 걸리는데, 재사용하면 그 비용을 한 번만 낸다. 재사용 경로가
    실패하면(드라이버/플랫폼 차이) 남은 뷰는 예전처럼 뷰마다 새 창으로 찍는다.
    """
    images: list[np.ndarray | None] = [None] * len(cam_transforms)
    scene = mesh.scene()
    scene.camera.resolution = resolution
    K = np.array(scene.camera.K)

    try:
        from trimesh.util import BytesIO
        from trimesh.viewer.windowed import SceneViewer

        scene.camera_transform = cam_transforms[0]
        window = SceneViewer(
            scene, start_loop=False, visible=True, resolution=resolution,
            fullscreen=False, resizable=False,
        )
        try:
            _draw_once(window)  # 새 창의 첫 프레임은 빈 화면으로 나온다
            for i, cam_to_world in enumerate(cam_transforms):
                scene.camera_transform = cam_to_world
                try:
                    _draw_once(window)
                    _draw_once(window)
                    file_obj = BytesIO()
                    window.save_image(file_obj)
                    images[i] = _decode_png(file_obj.getvalue())
                except Exception as exc:
                    # 예: 창이 잠깐 최소화되면 크기 0으로 on_resize가 터진다 -- 이 뷰만
                    # 아래 뷰별 렌더로 넘기고 같은 창으로 계속 간다.
                    print(f"[texture_crop] 뷰 {i} 재사용 렌더 실패, 이 뷰만 따로 렌더: {exc}")
        finally:
            window.close()
    except Exception as exc:
        print(f"[texture_crop] 창 재사용 렌더 실패, 뷰별 렌더로 전환: {exc}")

    for i, cam_to_world in enumerate(cam_transforms):
        if images[i] is not None:
            continue
        view_scene = mesh.scene()
        view_scene.camera.resolution = resolution
        view_scene.camera_transform = cam_to_world
        try:
            images[i] = _decode_png(view_scene.save_image(resolution=resolution))
        except Exception as exc:
            print(f"[texture_crop] 뷰 {i}/{len(cam_transforms)} 렌더링 실패, 건너뜀: {exc}")
    return images, K


def _project(points: np.ndarray, cam_to_world: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """world 좌표 점들을 픽셀 좌표 (u, v)와 카메라 앞쪽 깊이 z로 투영한다."""
    world_to_cam = np.linalg.inv(cam_to_world)
    p_cam = points @ world_to_cam[:3, :3].T + world_to_cam[:3, 3]
    z = -p_cam[:, 2]  # trimesh 카메라 규약: -Z를 바라봄
    z_safe = np.maximum(z, 1e-6)
    u = K[0, 0] * p_cam[:, 0] / z_safe + K[0, 2]
    v = K[1, 2] - K[1, 1] * p_cam[:, 1] / z_safe
    return u, v, z


def _splat_depth(
    projections: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    resolution: tuple[int, int],
    *,
    downscale: int = 2,
) -> np.ndarray:
    """점들을 찍어 만든 근사 z-buffer(픽셀별 가장 가까운 깊이, 빈 곳은 매우 큰 값).

    삼각형을 래스터화하지 않고 정점+면 중심만 찍는다(numpy만으로 충분히 빠름).
    점 사이 빈틈은 해상도를 `downscale`배 낮추고 3x3 최솟값 필터로 메운다.
    """
    w, h = resolution[0] // downscale, resolution[1] // downscale
    depth = np.full((h, w), np.inf)
    for u, v, z in projections:
        ui = np.floor(u / downscale).astype(np.int64)
        vi = np.floor(v / downscale).astype(np.int64)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & (z > 1e-6)
        np.minimum.at(depth, (vi[ok], ui[ok]), z[ok])
    depth = np.where(np.isfinite(depth), depth, 1e30).astype(np.float32)
    return cv2.erode(depth, np.ones((3, 3), np.uint8))


def multiview_skin_vote(
    mesh: trimesh.Trimesh,
    *,
    n_views: int = 16,
    resolution: tuple[int, int] = (640, 480),
    erode: int = 4,
    facing_dot_min: float = 0.05,
    center: np.ndarray | None = None,
    radius: float | None = None,
    occlusion_tolerance: float = 0.02,
    segmenter=None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """가상 카메라 `n_views`곳에서 렌더 -> 피부 분할 -> 정점별 투표를 집계한다.

    가시성은 "정점 법선이 카메라를 향하는가" + 점 스플랫 z-buffer
    (`_splat_depth()`)로 판정한다. 법선만 보면 다른 물체(바닥, 의자, 벽) 뒤에
    가려진 정점이 그 가린 물체의 픽셀로 "피부 아님" 표를 받아, 바닥에 닿은
    뒷꿈치/발바닥처럼 가려지는 뷰가 많은 부위의 득표율이 깎인다.

    Args:
        center, radius: 카메라가 도는 구의 중심/반지름. 생략하면 메쉬 전체를
            담는 구(경계상자 중심, 대각선의 0.9배).
        occlusion_tolerance: z-buffer보다 이만큼(카메라 거리 `radius` 대비
            비율) 뒤에 있는 정점까지는 보이는 것으로 친다.
        segmenter: 이미 로드한 세그멘터(없으면 새로 로드).

    Returns:
        (frac, seen, n_render_failed) -- `frac[v]`는 관측된 뷰 중 피부로 판정된
        비율(0~1), `seen[v]`는 한 번이라도 관측됐는지. 안 보인 정점의 `frac`은
        0(무의미, `seen`으로 걸러 쓸 것). `n_render_failed`는 렌더링 자체(디스플레이
        연결/GL 컨텍스트 등)가 실패해 건너뛴 뷰 수 -- 전부 실패하면 "피부 없음"이
        아니라 렌더링 문제로 봐야 한다.
    """
    v = mesh.vertices
    n = len(v)
    normals = mesh.vertex_normals
    face_centers = mesh.triangles_center
    if center is None:
        center = mesh.bounds.mean(axis=0)
    if radius is None:
        radius = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) * 0.9

    if segmenter is None:
        segmenter = load_skin_segmenter()
    skin_votes = np.zeros(n)
    seen_counts = np.zeros(n)

    cam_transforms = [_camera_transform_on_sphere(center, radius, i, n_views) for i in range(n_views)]
    images, K = _render_views(mesh, cam_transforms, resolution)
    n_render_failed = sum(img is None for img in images)
    w, h = resolution

    for cam_to_world, img in zip(cam_transforms, images):
        if img is None:
            continue
        mask = skin_only_mask(segmenter, img, erode=erode, rotations=SKIN_ROTATIONS, min_agree=SKIN_MIN_AGREE)

        u, px_v, z_cam = _project(v, cam_to_world, K)
        view_dir = cam_to_world[:3, 3] - v
        view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-12
        facing = np.einsum("ij,ij->i", normals, view_dir) > facing_dot_min
        in_frame = (z_cam > 1e-6) & (u >= 0) & (u < w) & (px_v >= 0) & (px_v < h)

        idxs = np.where(facing & in_frame)[0]
        downscale = 2
        depth = _splat_depth(
            [(u, px_v, z_cam), _project(face_centers, cam_to_world, K)], resolution, downscale=downscale,
        )
        nearest = depth[(px_v[idxs] / downscale).astype(np.int64), (u[idxs] / downscale).astype(np.int64)]
        idxs = idxs[z_cam[idxs] <= nearest + occlusion_tolerance * radius]

        pixel_skin = mask[px_v[idxs].astype(np.int64), u[idxs].astype(np.int64)] > 0
        skin_votes[idxs] += pixel_skin
        seen_counts[idxs] += 1

    if n_render_failed > 0:
        print(f"[texture_crop] 렌더링 실패 {n_render_failed}/{n_views}개 뷰 (나머지로 투표 진행)")

    seen = seen_counts > 0
    frac = np.zeros(n)
    frac[seen] = skin_votes[seen] / seen_counts[seen]
    return frac, seen, n_render_failed


def _typical_spacing(points: np.ndarray, tree: cKDTree | None = None) -> float:
    """전형적 정점 간격(가까운 이웃 5개까지 거리의 중앙값).

    UV 이음매로 복제된 정점(거리 0)이 절반을 넘으면 중앙값이 0이 돼, 이걸
    반경으로 쓰는 클러스터링이 전부 흩어진다(크롭 결과가 빈 메쉬) -- 그때는
    0이 아닌 거리만으로 다시 잰다.
    """
    if len(points) <= 1:
        return 1.0
    tree = tree or cKDTree(points)
    nn_dist, _ = tree.query(points, k=min(6, len(points)))
    nn_dist = nn_dist[:, 1:]
    spacing = float(np.median(nn_dist))
    if spacing <= 0 and (nn_dist > 0).any():
        spacing = float(np.median(nn_dist[nn_dist > 0]))
    return spacing


def _close_gaps(
    points: np.ndarray, mask: np.ndarray, *, radius_mult: float = 15.0, spacing: float | None = None,
) -> np.ndarray:
    """`mask`를 공간적으로 닫힘(팽창 후 침식) 처리해 작은 빈틈만 메운다.

    다중뷰 투표는 "관측 안 됨/애매함"으로 생긴 진짜 빈 구멍을 남기는데,
    `finishing.fill_small_holes()`는 메쉬 경계 루프 기준이라 이런 넓은
    미관측 영역은 못 메운다. 팽창-침식은 경계는 거의 그대로 두면서 팽창
    반경보다 좁은 구멍만 골라 메운다.

    Args:
        points: 정점 좌표.
        mask: 채택된(True) 정점 표시.
        radius_mult: 메울 빈틈의 최대 반경(전형적 정점 간격의 배수).
        spacing: 이미 잰 전형적 정점 간격(없으면 여기서 잰다).
    """
    if spacing is None:
        spacing = _typical_spacing(points)
    radius = spacing * radius_mult

    fg_idx = np.where(mask)[0]
    if len(fg_idx) == 0:
        return mask

    fg_tree = cKDTree(points[fg_idx])
    dist_to_fg, _ = fg_tree.query(points, k=1, workers=-1)
    dilated = mask | (dist_to_fg <= radius)

    bg_idx = np.where(~dilated)[0]
    if len(bg_idx) == 0:
        return dilated  # 배경이 하나도 안 남았으면 침식 대상 없음(원본과 동일 동작)

    bg_tree = cKDTree(points[bg_idx])
    dilated_idx = np.where(dilated)[0]
    dist_to_bg, _ = bg_tree.query(points[dilated_idx], k=1, workers=-1)

    eroded = dilated.copy()
    eroded[dilated_idx[dist_to_bg <= radius]] = False
    return eroded


def _voted_cluster_of_foot(
    points: np.ndarray,
    mask: np.ndarray,
    confidence: np.ndarray,
    *,
    radius_mult: float = 10.0,
    spacing: float | None = None,
) -> np.ndarray:
    """`mask`(득표 통과 정점)를 공간 반경으로 묶어, "확실한 발"
    (`confident_skin_points()`)이 든 덩어리만 남긴 마스크를 반환한다.

    빈틈 닫힘(`_close_gaps()`) *전에* 불러야 한다 -- 발 옆 배경(나무 받침대,
    바닥 등)도 군데군데 피부로 득표하는데, 닫힘은 득표 조각 사이를 반경의
    두 배까지 이어 붙이므로, 그대로 닫으면 발과 떨어진 배경 조각까지 한
    덩어리로 메워져 배경이 발보다 커진다. 발과 이어진 득표 덩어리만 남기고
    닫으면 발 안쪽의 빈틈(득표 없는 발바닥/뒷꿈치)만 메워진다.

    "확실한 발"이 없으면(득표율이 전부 낮음) 가장 큰 덩어리를 남긴다.
    """
    idx = np.where(mask)[0]
    if len(idx) <= 1:
        return mask
    if spacing is None:
        spacing = _typical_spacing(points)
    voted = points[idx]
    tree = cKDTree(voted)
    pairs = tree.query_pairs(max(spacing * radius_mult, 1e-9), output_type="ndarray")
    if len(pairs) == 0:
        return mask
    graph = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx)))
    n_clusters, labels = csg.connected_components(graph, directed=False)
    if n_clusters <= 1:
        return mask

    core = confident_skin_points(points, confidence, spacing=spacing)
    if len(core) > 0:
        _, nearest = tree.query(core, k=1)
        best = int(np.bincount(labels[nearest], minlength=n_clusters).argmax())
    else:
        best = int(np.bincount(labels).argmax())
    out = np.zeros(len(points), dtype=bool)
    out[idx[labels == best]] = True
    return out


def _largest_spatial_cluster(points: np.ndarray, *, radius_mult: float = 10.0) -> np.ndarray:
    """점들을 공간적 반경으로 묶어 가장 큰 덩어리의 로컬 인덱스를 반환한다.

    텍스처 메쉬는 UV 이음매 때문에 위상(topology) 기반 연결요소 판정이
    실제보다 훨씬 잘게 쪼개진다(모듈 docstring 참고) -- 공간 반경 기반이라야
    맞는 결과가 나온다.
    """
    tree = cKDTree(points)
    radius = max(_typical_spacing(points, tree) * radius_mult, 1e-9)

    pairs = tree.query_pairs(radius, output_type="ndarray")
    n = len(points)
    if len(pairs) == 0:
        return np.array([0]) if n else np.array([], dtype=np.int64)
    graph = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = csg.connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    biggest_label = int(sizes.argmax())
    return np.where(labels == biggest_label)[0]


def _restore_enclosed_holes(mesh: trimesh.Trimesh, keep: np.ndarray, *, max_ratio: float = 0.1) -> np.ndarray:
    """크롭에서 빠졌지만 사방이 크롭으로 둘러싸인 원본 표면을 되살린 마스크를 반환한다.

    빠진 정점들을 원본 메쉬의 연결로 묶으면 배경은 하나의 큰 덩어리로 이어지고,
    발 안쪽의 구멍은 크롭하고만 맞닿은 작은 덩어리로 남는다. 후자만 되살린다 --
    새 표면을 지어내지 않고 원본 그대로 복구하므로 형태가 왜곡되지 않는다.

    Args:
        keep: 크롭에 남긴 정점 표시.
        max_ratio: 되살릴 덩어리의 최대 크기(남긴 정점 수 대비).
    """
    # UV 이음매에서 복제된 정점을 위치로 합쳐야 연결이 끊기지 않는다.
    _, welded = np.unique(np.asarray(mesh.vertices), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    n = int(welded.max()) + 1
    kept = np.zeros(n, dtype=bool)
    kept[welded[keep]] = True

    faces = welded[mesh.faces]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges, n_faces = np.unique(edges, axis=0, return_counts=True)

    inner = edges[~kept[edges].any(axis=1)]
    graph = sp.coo_matrix((np.ones(len(inner)), (inner[:, 0], inner[:, 1])), shape=(n, n))
    n_groups, labels = csg.connected_components(graph, directed=False)

    enclosed = np.bincount(labels[~kept], minlength=n_groups) <= max_ratio * kept.sum()
    touches = np.zeros(n_groups, dtype=bool)
    border = edges[kept[edges].sum(axis=1) == 1]
    touches[labels[np.where(kept[border[:, 0]], border[:, 1], border[:, 0])]] = True
    # 원본 메쉬의 끝(열린 모서리)에 닿은 덩어리는 둘러싸인 구멍이 아니라 가장자리 조각이다.
    enclosed[labels[edges[n_faces == 1].ravel()]] = False
    restore = ~kept & enclosed[labels] & touches[labels]
    return keep | restore[welded]


def _weld_uv_seams(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """UV/노멀이 달라 복제된, 같은 3D 위치의 정점들을 하나로 합친다.

    분류가 끝나 텍스처가 더 이상 필요 없는 시점에 불러 위상 기반 후처리
    (`finishing.postprocess_mesh` 등)가 정상 동작하게 만든다.
    """
    out = mesh.copy()
    out.merge_vertices(merge_tex=True, merge_norm=True)
    return out


@dataclass(slots=True)
class TextureCropResult:
    """`extract_by_skin_vote()`의 산출물."""

    mesh: trimesh.Trimesh
    n_input_vertices: int
    n_voted_skin: int
    n_final_vertices: int
    #: `mesh.vertices`와 1:1 대응하는 피부 득표율(0~1). 빈틈 메움으로 딸려온
    #: 정점(득표 없음)은 0 -- 크롭에는 남기되 "확실한 발"과 구분하는 용도
    #: (`confident_skin_points()`).
    skin_confidence: np.ndarray


def _focus_region(points: np.ndarray, *, spatial_cluster_radius_mult: float) -> tuple[np.ndarray, float]:
    """1차 투표를 통과한 점들 중 가장 큰 덩어리의 (중심, 반지름)을 구한다.

    반지름은 중심에서 95백분위 거리 -- 덩어리 끝에 붙은 오검출 몇 점 때문에
    2차 화면이 쓸데없이 넓어지지 않게 한다.
    """
    cluster = points[_largest_spatial_cluster(points, radius_mult=spatial_cluster_radius_mult)]
    center = np.median(cluster, axis=0)
    radius = float(np.percentile(np.linalg.norm(cluster - center, axis=1), 95))
    return center, radius


def extract_by_skin_vote(
    mesh: trimesh.Trimesh,
    *,
    n_views: int = 16,
    resolution: tuple[int, int] = (640, 480),
    vote_threshold: float = 0.5,
    close_gap_radius_mult: float = 25.0,
    spatial_cluster_radius_mult: float = 10.0,
    refine: bool = True,
    refine_frame_margin: float = 1.5,
    refine_crop_margin: float = 2.0,
) -> TextureCropResult:
    """2단계 `multiview_skin_vote()` + 빈틈 닫힘 + 공간 클러스터링 + UV 이음매 용접까지 엮은 진입점.

    1차(스캔 전체)는 발이 어디 있는지만 찾고, 2차(발 주변만 잘라 화면에 꽉
    차게)의 득표율로 최종 판정한다 -- 이유는 모듈 docstring 참고.

    Args:
        vote_threshold: 관측된 뷰 중 이 비율 이상 피부로 보인 정점만 채택.
        close_gap_radius_mult: 빈틈 닫힘(`_close_gaps()`) 반경. 0이면 끔.
        spatial_cluster_radius_mult: 공간 클러스터링 반경(전형적 정점 간격의 배수).
        refine: 2차(확대) 투표를 할지. 끄면 1차 결과만으로 판정한다.
        refine_frame_margin: 2차 화면에 담을 범위(1차로 찾은 덩어리 반지름의
            배수). 1차가 놓친 발목/뒷꿈치까지 화면에 들어오게 여유를 둔다.
        refine_crop_margin: 2차에서 렌더/투표할 범위(같은 배수). 이 밖의
            정점은 발 후보에서 빠진다.
    """
    segmenter = load_skin_segmenter()
    frac, seen, n_render_failed = multiview_skin_vote(
        mesh, n_views=n_views, resolution=resolution, segmenter=segmenter,
    )
    if not seen.any():
        raise RuntimeError(
            f"렌더링이 전부 실패해 발을 찾을 수 없습니다 ({n_render_failed}/{n_views}개 뷰 실패) -- "
            "디스플레이/GL 연결 또는 서버 부하 문제일 수 있습니다(피부 인식 문제 아님)."
        )
    fg = seen & (frac >= vote_threshold)
    n_coarse = int(fg.sum())
    confidence = np.where(seen, frac, 0.0)
    if n_coarse == 0:
        raise RuntimeError("피부로 판정된 정점이 하나도 없습니다 -- vote_threshold를 낮추거나 n_views를 늘려보세요.")

    n_voted = n_coarse
    if refine:
        focus_center, focus_radius = _focus_region(
            mesh.vertices[fg], spatial_cluster_radius_mult=spatial_cluster_radius_mult,
        )
        near = np.linalg.norm(mesh.vertices - focus_center, axis=1) <= focus_radius * refine_crop_margin
        near_idx = np.where(near)[0]
        focus_mesh = _remove_vertices(mesh, near)
        # 구(반지름 focus_radius * margin)가 화면의 좁은 쪽 시야각에 딱 들어오는 거리.
        half_fov = np.radians(float(np.min(focus_mesh.scene().camera.fov))) / 2
        cam_distance = focus_radius * refine_frame_margin / np.sin(half_fov)
        fine_frac, fine_seen, fine_failed = multiview_skin_vote(
            focus_mesh, n_views=n_views, resolution=resolution, segmenter=segmenter,
            center=focus_center, radius=cam_distance,
        )
        fine_fg = fine_seen & (fine_frac >= vote_threshold)
        fine_confidence = np.where(fine_seen, fine_frac, 0.0)
        if len(focus_mesh.vertices) != len(near_idx):
            # 면에 하나도 안 걸린 정점이 빠져 인덱스가 밀린 경우 -- 좌표로 다시 맞춘다.
            _, nearest = cKDTree(focus_mesh.vertices).query(mesh.vertices[near_idx], k=1)
            fine_fg = fine_fg[nearest]
            fine_confidence = fine_confidence[nearest]
        if fine_fg.any():
            fg = np.zeros(len(mesh.vertices), dtype=bool)
            fg[near_idx] = fine_fg
            n_voted = int(fg.sum())
            confidence = np.zeros(len(mesh.vertices))
            confidence[near_idx] = fine_confidence
        else:
            print(f"[texture_crop] 2차(확대) 투표 결과가 비어 1차 결과를 씁니다(렌더 실패 {fine_failed}/{n_views})")

    # 발과 떨어진 득표 조각(피부색 배경)은 빈틈 닫힘 전에 버린다 -- 닫힘이
    # 그 조각까지 이어 붙여 배경을 통째로 끌고 오는 걸 막는다.
    spacing = _typical_spacing(mesh.vertices)
    fg = _voted_cluster_of_foot(
        mesh.vertices, fg, confidence, radius_mult=spatial_cluster_radius_mult, spacing=spacing,
    )
    n_foot_cluster = int(fg.sum())

    n_closed = n_foot_cluster
    if close_gap_radius_mult > 0:
        fg = _close_gaps(mesh.vertices, fg, radius_mult=close_gap_radius_mult, spacing=spacing)
        n_closed = int(fg.sum())

    fg_idx = np.where(fg)[0]
    cluster_local = _largest_spatial_cluster(mesh.vertices[fg_idx], radius_mult=spatial_cluster_radius_mult)
    keep_idx = fg_idx[cluster_local]

    final_mask = np.zeros(len(mesh.vertices), dtype=bool)
    final_mask[keep_idx] = True
    final_mask = _restore_enclosed_holes(mesh, final_mask)
    n_restored = int(final_mask.sum()) - len(keep_idx)
    keep_idx = np.where(final_mask)[0]
    cropped = _remove_vertices(mesh, final_mask)
    welded = _weld_uv_seams(cropped)
    # 용접으로 정점 순서/개수가 바뀌므로 득표율은 좌표로 다시 맞춘다.
    _, source = cKDTree(mesh.vertices[keep_idx]).query(welded.vertices, k=1)
    skin_confidence = confidence[keep_idx][source]

    print(
        f"[texture_crop] 다중뷰 피부투표: 정점 {len(mesh.vertices):,} -> "
        f"1차 통과 {n_coarse:,} -> 2차 통과 {n_voted:,} -> 발 덩어리 {n_foot_cluster:,} -> "
        f"빈틈닫힘 {n_closed:,} -> 둘러싸인 구멍 복구 +{n_restored:,} -> "
        f"최대덩어리+용접 {len(welded.vertices):,}"
    )
    return TextureCropResult(
        mesh=welded, n_input_vertices=len(mesh.vertices),
        n_voted_skin=n_voted, n_final_vertices=len(welded.vertices),
        skin_confidence=skin_confidence,
    )


def confident_skin_points(
    points: np.ndarray,
    skin_confidence: np.ndarray,
    *,
    min_confidence: float = 0.5,
    erode_radius_mult: float = 3.0,
    cluster_radius_mult: float = 3.0,
    spacing: float | None = None,
) -> np.ndarray:
    """득표율이 높은 정점 중 한 덩어리로 뭉친 "확실한 발" 점들의 좌표를 반환한다.

    크롭 결과에는 발에 맞닿은 배경(바닥, 의자, 옷)이 딸려올 수 있고, 발
    자체도 득표가 0인 부위(발바닥/뒷꿈치)가 있어 득표율만으로는 둘을 완전히
    가를 수 없다. 그래서 크롭(어느 득표 덩어리가 발인가)과 그 뒤 단계(방향
    탐지, 발바닥 높이, 조각 선택)가 "발이 어디인가"를 따로 알 수 있게 한다.

    득표율이 낮은 정점에 가까운 테두리를 깎은 뒤(가는 띠로 이어진 오검출
    조각이 떨어짐) 가장 큰 덩어리만 남긴다. 조건을 만족하는 점이 없으면 빈 배열.
    """
    strong = skin_confidence >= min_confidence
    if not strong.any():
        return np.empty((0, 3))
    if spacing is None:
        spacing = _typical_spacing(points)
    core = points[strong]
    if (~strong).any():
        dist_to_weak, _ = cKDTree(points[~strong]).query(core, k=1)
        eroded = core[dist_to_weak > spacing * erode_radius_mult]
        if len(eroded) > 0:
            core = eroded
    pairs = cKDTree(core).query_pairs(spacing * cluster_radius_mult, output_type="ndarray")
    if len(pairs) == 0:
        return core
    graph = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(core), len(core)))
    _, labels = csg.connected_components(graph, directed=False)
    return core[labels == np.bincount(labels).argmax()]
