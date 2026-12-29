"""완성된 발 메쉬(4_final.glb 등)에서 발 템플릿 점군 npz를 만든다.

사용법::

    python scripts/build_sole_templates.py path/to/a/4_final.glb path/to/b/4_final.glb ...

각 메쉬를 다음처럼 정규화한다(`foot_engine.sole_template` 전제):
    - 길이(X 분포 0.2~99.8 백분위) = 1로 스케일
    - 발바닥 Y=0, 너비(Z) 중앙 0
    - 발가락이 +X가 되도록 필요하면 Y축 기준 180도 회전
    - 발목 위(Y >= 0.22)는 자세 차이가 커서 뺀다
    - 정규화 점을 `--points`개(기본 500) 뽑아 저장

거울상 템플릿은 저장하지 않는다(`sole_template`이 실행 때 만든다).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

ANKLE_CUT = 0.22  #: 정규화 길이 대비 이 높이 위는 템플릿에서 뺀다.
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "src" / "foot_engine" / "assets" / "sole_templates.npz"


def normalized_points(mesh_path: Path, n_points: int, rng: np.random.Generator) -> np.ndarray:
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    P, _ = trimesh.sample.sample_surface(mesh, 20_000, seed=rng)
    P = np.asarray(P, dtype=np.float64)

    x0, x1 = np.percentile(P[:, 0], [0.2, 99.8])
    P[:, 0] -= (x0 + x1) / 2
    P[:, 1] -= np.percentile(P[:, 1], 0.5)
    z0, z1 = np.percentile(P[:, 2], [1, 99])
    P[:, 2] -= (z0 + z1) / 2
    P /= (x1 - x0)

    # 발뒤꿈치/발목 쪽이 더 높은 쪽이 -X가 되도록 맞춘다(발가락 +X).
    hi_neg = np.percentile(P[P[:, 0] < -0.2, 1], 95)
    hi_pos = np.percentile(P[P[:, 0] > 0.2, 1], 95)
    if hi_pos > hi_neg:
        P[:, 0] *= -1
        P[:, 2] *= -1

    P = P[P[:, 1] < ANKLE_CUT]
    if len(P) < n_points:
        raise ValueError(f"{mesh_path.name}: 템플릿 점이 부족합니다({len(P)}개)")
    return P[rng.choice(len(P), n_points, replace=False)].astype(np.float32)


def source_name(mesh_path: Path) -> str:
    """작업 폴더(`webapp/jobs/<id>/`)의 meta.json에 적힌 원본 파일명을 쓴다.

    완성본 파일명(4_final.glb)은 모든 작업이 같아서 템플릿 이름으로 못 쓴다.
    """
    meta = mesh_path.parent / "meta.json"
    if meta.exists():
        import json

        original = json.loads(meta.read_text(encoding="utf-8")).get("original_filename")
        if original:
            return str(original)
    return mesh_path.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("meshes", nargs="+", type=Path, help="완성된 발 메쉬(GLB 등) 여러 개")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--points", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    names, clouds = [], []
    for path in args.meshes:
        name = source_name(path)
        names.append(name)
        clouds.append(normalized_points(path, args.points, rng))
        print(f"[template] {name}: {args.points}점")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, names=np.array(names), points=np.stack(clouds))
    print(f"[template] 저장: {args.out} ({len(names)}개)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
