"""GLB(색/텍스처 있는 원본) 하나로 "발 검출 → 정렬 → 발목 절단(수동) →
정리/스무딩 → 접지 노드 계산"까지 잇는, 웹앱 마법사(`webapp/app.py`,
`stage1_orientation_worker.py`)가 직접 호출하는 함수들.

마법사 흐름(각 단계 구현은 다른 모듈에 있음, 여기는 순서만 고정):
    1. `crop_foot_mesh()` -- `texture_crop.extract_by_skin_vote()`로 다중뷰
       피부분할 투표해 발 부위만 크롭 (`stage1_orientation_worker.py`가 호출)
    2. `align_for_manual_cut()` -- 고른 방향으로 정렬만(자르기 전)
    3. `cut_and_finish_mesh()` -- 사람이 고른 높이에서 절단 + `finishing.
       postprocess_mesh()`(배경 파편 제거+스무딩+구멍 메움) + 스케일 +
       `align.decimate_mesh()`(정점 수 맞춤) +
       `align.find_floor_contact_mask()`(접지 노드)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from .align import (
    DEFAULT_REFERENCE_LENGTH_MM,
    DEFAULT_TARGET_VERTICES,
    align_sole_down,
    find_sole_level,
    sole_down_frame,
    cut_at_height,
    decimate_mesh,
    find_floor_contact_mask,
    prune_far_fragments,
    rest_on_floor,
    to_z_up,
)
from .crop import _remove_vertices
from .branch_cut import pick_most_foot_like, suggest_neck_components
from .finishing import count_points_on_mesh, keep_foot_component, postprocess_mesh
from .geometry import measured_length
from .texture_crop import confident_skin_points, extract_by_skin_vote, load_textured_mesh


@dataclass(slots=True)
class FootPipelineResult:
    """`cut_and_finish_mesh()` 결과."""

    mesh: trimesh.Trimesh
    n_input_vertices: int
    scale_factor: float  #: 원본 대비 적용된 스케일 배율.
    up_axis: str  #: "Z" 또는 "Y" -- `floor_contact_mask`가 어느 축 기준인지.
    floor_contact_mask: np.ndarray | None  #: `mesh.vertices`와 1:1 대응하는 불리언 배열.


def crop_foot_mesh(
    mesh_path: str | Path,
    *,
    n_views: int = 16,
    resolution: int = 640,
    vote_threshold: float = 0.35,
    close_gap_radius_mult: float = 25.0,
    return_focus_points: bool = False,
) -> tuple[trimesh.Trimesh, int] | tuple[trimesh.Trimesh, int, np.ndarray]:
    """색/텍스처가 있는 메쉬 파일에서 발 부위만 찾아 잘라낸다.

    `texture_crop.extract_by_skin_vote()`를 감싼 것 -- 인자 설명은 그쪽
    docstring 참고. 마법사 2단계(방향 후보 계산, `stage1_orientation_worker.py`)가
    부른다.

    Args:
        mesh_path: 입력 메쉬 파일 경로(GLB 등).
        n_views: 가상 카메라로 렌더할 시점 개수(1차/2차 투표 각각).
        resolution: 렌더 해상도(가로 픽셀, 세로는 자동으로 0.75배).
        vote_threshold: 관측된 뷰 중 이 비율 이상 피부로 보인 정점만 채택.
        close_gap_radius_mult: 작은 빈틈을 메우는 반경(전형적 정점 간격의 배수).
        return_focus_points: True면 "확실한 발" 점들도 함께 돌려준다 --
            `sole_direction_candidates_for_mesh(focus_points=...)`에 넘겨,
            크롭에 딸려온 배경이 발바닥 방향 후보를 흐리지 않게 한다.

    Returns:
        (크롭된 메쉬, 입력 메쉬 정점 수) 또는 `return_focus_points`면
        (크롭된 메쉬, 입력 메쉬 정점 수, "확실한 발" 점 좌표 (n, 3)).
    """
    mesh_path = Path(mesh_path)
    mesh = load_textured_mesh(mesh_path)
    n_input = len(mesh.vertices)
    print(f"[foot-pipeline] 입력: {mesh_path} (정점 {n_input:,}개)")

    result = extract_by_skin_vote(
        mesh, n_views=n_views, resolution=(resolution, int(resolution * 0.75)),
        vote_threshold=vote_threshold, close_gap_radius_mult=close_gap_radius_mult,
    )
    out_mesh = result.mesh

    if return_focus_points:
        return out_mesh, n_input, confident_skin_points(out_mesh.vertices, result.skin_confidence)
    return out_mesh, n_input


def align_for_manual_cut(
    cropped_mesh: trimesh.Trimesh,
    *,
    down_direction: np.ndarray,
    focus_points: np.ndarray | None = None,
    below_sole_margin_ratio: float = 0.015,
    return_focus_points: bool = False,
) -> trimesh.Trimesh | tuple[trimesh.Trimesh, np.ndarray | None]:
    """마법사 3단계(절단 위치): 배경 파편을 지우고 발바닥 방향으로 정렬만
    한다(자르기/스케일은 다음 단계).

    `focus_points`가 있으면 발바닥이 Y=0에 오도록 옮기고, 그보다 아래로
    늘어진 배경 조각은 잘라낸다 -- 안 그러면 가장 낮은 배경이 "바닥"이 돼
    발이 공중에 뜬다. 조각이 여럿으로 갈리면 크기가 아니라 `focus_points`가
    든 조각을 발로 남긴다.

    Args:
        cropped_mesh: `crop_foot_mesh()`가 만든 크롭 결과.
        down_direction: 발바닥 방향(사람이 2단계에서 고른 후보).
        focus_points: `crop_foot_mesh(return_focus_points=True)`가 준 "확실한
            발" 점들(크롭 메쉬와 같은 좌표계).
        below_sole_margin_ratio: 발바닥 아래로 이만큼(발 길이 대비)은 남긴다
            (발바닥 높이 추정 오차로 뒷꿈치 끝이 깎이지 않게).
        return_focus_points: True면 정렬 좌표계로 옮긴 `focus_points`도 같이
            돌려준다(`cut_and_finish_mesh(focus_points=...)`에 넘길 것). 없으면 None.
    """
    mesh, _, _ = keep_foot_component(cropped_mesh, focus_points)
    aligned = align_sole_down(mesh, down_direction=down_direction)
    if focus_points is None or len(focus_points) < 50:
        return (aligned, None) if return_focus_points else aligned

    origin, axes = sole_down_frame(mesh, down_direction=down_direction)
    aligned_focus = (np.asarray(focus_points, dtype=np.float64) - origin) @ axes
    sole_y = find_sole_level(aligned, focus_points=aligned_focus)
    aligned.apply_translation([0.0, -sole_y, 0.0])
    aligned_focus = aligned_focus - [0.0, sole_y, 0.0]

    margin = float(np.ptp(aligned.vertices[:, 0])) * below_sole_margin_ratio
    keep = aligned.vertices[:, 1] >= -margin
    if not keep.all():
        n_before = len(aligned.vertices)
        trimmed, _, _ = keep_foot_component(_remove_vertices(aligned, keep), aligned_focus)
        if len(trimmed.faces) > 0:
            aligned = trimmed
            print(f"[align] 발바닥 아래 배경 제거: 정점 {n_before:,} -> {len(aligned.vertices):,}")
    return (aligned, aligned_focus) if return_focus_points else aligned


def cut_and_finish_mesh(
    aligned_mesh: trimesh.Trimesh,
    *,
    cut_y: float,
    n_input_vertices: int = 0,
    reference_length_mm: float | None = None,
    z_up: bool = True,
    prune_neck_fragments: bool = True,
    prune_neck_fragments_kwargs: dict | None = None,
    postprocess: bool = True,
    sand_iterations: int = 3,
    curvature_iterations: int = 150,
    finish_smooth_iterations: int = 10,
    fill_holes_max_diameter_ratio: float = 0.05,
    fill_round_holes_enabled: bool = True,
    fill_round_holes_min_circularity: float = 0.5,
    floor_contact_tolerance_mm: float | None = 2.0,
    target_vertices: int | None = DEFAULT_TARGET_VERTICES,
    decimate_smooth_after: bool = True,
    focus_points: np.ndarray | None = None,
) -> FootPipelineResult:
    """마법사 4단계("저장" 버튼): `align_for_manual_cut()`이 만든 메쉬를
    사람이 고른 `cut_y` 높이에서 자르고 스케일+정리+스무딩+해상도 맞춤까지
    마무리한다.

    스무딩은 절단 전에 하고(먼저 표면을 매끈하게 만들면 절단면 자체가
    깨끗하게 나옴), 스케일은 절단과 파편 정리가 다 끝난 뒤에 계산한다(그
    전 길이엔 다리나 배경 조각까지 포함돼 있어 발 길이 기준으로 못 씀).

    `focus_points`("확실한 발")가 있으면 조각을 고르는 모든 단계(부유 파편,
    절단 후 조각, 목에서 갈린 조각)와 바닥 접지를 "가장 큰 조각/가장 낮은
    점" 대신 그 점들 기준으로 한다 -- 배경 조각이 발보다 커도 발이 남는다.

    Args:
        aligned_mesh: `align_for_manual_cut()`의 결과.
        cut_y: 사람이 고른 절단 높이(Y).
        reference_length_mm: 자기신고 발 길이(mm). 없으면 임시 기준값 사용.
        postprocess: 절단 전 스무딩(구멍 메움/사포질/고곡률 완화)을 할지.
        prune_neck_fragments: 정렬 후 잘록해졌다 넓어지는 지점에서 배경
            파편을 잘라낼지.
        floor_contact_tolerance_mm: 지정하면 바닥에서 이 거리(mm) 이내
            정점을 표시하는 마스크를 같이 계산한다.
        target_vertices: 최종 정점 수를 이 값 근방으로 맞춘다(`decimate_mesh()`).
            None이면 축약하지 않는다.
        decimate_smooth_after: 축약 직후 마감 스무딩을 할지.
        focus_points: `align_for_manual_cut(return_focus_points=True)`가 준
            점들(`aligned_mesh`와 같은 좌표계 -- 뷰어에서 기울였으면 같은
            회전을 적용한 것).
    """
    has_focus = focus_points is not None and len(focus_points) >= 50
    focus = np.asarray(focus_points, dtype=np.float64) if has_focus else None

    mesh = aligned_mesh
    if has_focus:
        mesh, _, _ = keep_foot_component(mesh, focus)
    if postprocess:
        mesh, _ = postprocess_mesh(
            mesh,
            keep_largest=not has_focus,
            sand_iterations=sand_iterations,
            curvature_iterations=curvature_iterations,
            finish_smooth_iterations=finish_smooth_iterations,
            fill_holes_max_diameter_ratio=fill_holes_max_diameter_ratio,
            fill_round_holes_enabled=fill_round_holes_enabled,
            fill_round_holes_min_circularity=fill_round_holes_min_circularity,
        )

    mesh = cut_at_height(mesh, cut_y, focus_points=focus)
    mesh = prune_far_fragments(mesh, focus_points=focus)

    if prune_neck_fragments:
        n_before = len(mesh.vertices)
        components = suggest_neck_components(mesh, **(prune_neck_fragments_kwargs or {}))
        if len(components) > 1:
            on_foot = [count_points_on_mesh(c.mesh, focus) for c in components] if has_focus else []
            if on_foot and max(on_foot) > 0:
                chosen, how = components[int(np.argmax(on_foot))], "발 위치"
            else:
                chosen, how = pick_most_foot_like(components), "발 모양 점수"
            mesh = chosen.mesh
            print(
                f"[cut] 목(neck) 감지로 파편 조각 분리: {len(components)}개 중 "
                f"{how}로 채택(정점 {n_before:,} -> {len(mesh.vertices):,})"
            )

    resolved_reference_length_mm = reference_length_mm
    if resolved_reference_length_mm is None:
        resolved_reference_length_mm = DEFAULT_REFERENCE_LENGTH_MM
        print(
            f"[스케일] 자기신고 발길이 없음 — placeholder {DEFAULT_REFERENCE_LENGTH_MM:.0f}mm 기준으로"
            " 스케일링(절대 축척 아님, 형태 비교/시각화용 임시값 — 실사용 전 반드시 확인할 것)"
        )
    own_length = measured_length(mesh.vertices)
    scale_factor = resolved_reference_length_mm / own_length
    mesh.apply_scale(scale_factor)
    print(
        f"[스케일] 메쉬 자체 PCA 길이 {own_length:.4f}(입력 메쉬 임의 단위) -> "
        f"{resolved_reference_length_mm:.1f}mm 기준(x{scale_factor:.4f})"
    )
    if has_focus:
        focus = focus * scale_factor

    if target_vertices is not None:
        mesh = decimate_mesh(mesh, target_vertices=target_vertices, smooth_after=decimate_smooth_after)

    mesh = rest_on_floor(mesh, focus_points=focus)

    floor_contact_mask: np.ndarray | None = None
    if floor_contact_tolerance_mm is not None:
        floor_contact_mask = find_floor_contact_mask(mesh, tolerance_mm=floor_contact_tolerance_mm, up_axis=1)

    if z_up:
        mesh = to_z_up(mesh)

    return FootPipelineResult(
        mesh=mesh,
        n_input_vertices=n_input_vertices,
        scale_factor=scale_factor,
        up_axis="Z" if z_up else "Y",
        floor_contact_mask=floor_contact_mask,
    )
