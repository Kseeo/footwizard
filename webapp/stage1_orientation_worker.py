"""마법사 2단계 워커 -- 발을 크롭하고 방향 후보들을 미리보기 이미지로 저장한다.

app.py가 3D 렌더링을 서버 본체와 분리하려고 매 요청마다 별도 프로세스로 띄운다.
결과는 stdout에 JSON 한 줄로 출력(그 외 로그는 stderr).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from foot_engine.align import align_sole_down, sole_direction_candidates_for_mesh  # noqa: E402
from foot_engine.finishing import keep_foot_component  # noqa: E402
from foot_engine.pipeline import crop_foot_mesh  # noqa: E402


def _write_progress(job_dir: Path, step: str, message: str, current: int | None = None, total: int | None = None) -> None:
    """app.py의 폴링 라우트(GET /api/stage1_orientation_progress/<job_id>)가 읽는
    진행상황 파일. 임시파일에 쓰고 rename해서 읽는 쪽이 항상 완전한 JSON만 보게 한다."""
    progress_path = job_dir / "1a_progress.json"
    payload = {"step": step, "message": message}
    if current is not None:
        payload["current"] = current
    if total is not None:
        payload["total"] = total
    tmp = progress_path.with_suffix(progress_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(progress_path)


def _render_preview(mesh: trimesh.Trimesh, out_path: Path) -> None:
    """방향 확인용 빠른 미리보기 한 장(발바닥이 아래로 가게 정렬된 상태에서 옆에서 봄)."""
    scene = mesh.scene()
    scene.set_camera(angles=[0, 0, 0], distance=mesh.scale * 0.9, center=mesh.centroid)
    png = scene.save_image(resolution=(360, 360))
    out_path.write_bytes(png)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output_cropped", required=True)
    p.add_argument("--job_dir", required=True)
    # 웹앱이 5개씩 보여주며 "더 보기"로 재크롭 없이 넘기므로 10개를 미리 뽑아둔다.
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--result_json", required=True)
    args = p.parse_args()
    job_dir = Path(args.job_dir)

    _write_progress(job_dir, "crop", "발 영역을 추출하는 중...")
    cropped_mesh, _, focus_points = crop_foot_mesh(args.input, return_focus_points=True)
    out_cropped = Path(args.output_cropped)
    cropped_mesh.export(out_cropped)
    # 3단계(app.py의 align_for_cut)가 발바닥 높이를 잡을 때 다시 쓴다.
    np.save(job_dir / "1a_focus_points.npy", focus_points)

    _write_progress(job_dir, "components", "메쉬 조각을 정리하는 중...")
    # 후보 계산과 같은 전처리(발이 든 조각만 남기기)를 거쳐야 좌표계가 맞는다.
    largest, _, _ = keep_foot_component(cropped_mesh, focus_points)

    _write_progress(job_dir, "candidates", "발바닥 방향 후보를 계산하는 중...")
    # 크롭에는 발 옆 배경이 딸려올 수 있어, 접점 수는 "확실한 발" 근처 표면으로만 센다.
    candidates = sole_direction_candidates_for_mesh(cropped_mesh, k=args.k, focus_points=focus_points)

    info = {"cropped_file": out_cropped.name, "candidates": []}
    for i, cand in enumerate(candidates):
        _write_progress(
            job_dir, "rendering", "미리보기 렌더링 중...",
            current=i + 1, total=len(candidates),
        )
        try:
            aligned = align_sole_down(largest, down_direction=cand.direction)
            thumb_name = f"1a_cand{i}.png"
            _render_preview(aligned, job_dir / thumb_name)
        except Exception as exc:
            print(f"candidate {i} render failed, skipping: {exc}", file=sys.stderr)
            continue
        info["candidates"].append({
            "index": i,
            "score": cand.score,
            "direction": cand.direction.tolist(),
            "thumbnail": thumb_name,
        })

    if not info["candidates"]:
        print("all candidate renders failed", file=sys.stderr)
        return 1

    Path(args.result_json).write_text(json.dumps(info), encoding="utf-8")
    _write_progress(job_dir, "done", "완료")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
