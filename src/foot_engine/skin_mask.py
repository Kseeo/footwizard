"""MediaPipe Selfie Multiclass로 이미지에서 "피부만" 마스크를 뽑는 유틸.

`texture_crop.py`가 다중 뷰 피부분할 투표로 스캔에서 발 부위를 크롭할 때 쓴다.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# MediaPipe Selfie Multiclass 클래스 id. body-skin/face-skin만 "피부"로 취급 —
# clothes(옷)/hair(머리카락)/others(장신구)는 제외한다. 주의: 손도 body-skin으로
# 잡히므로 이걸로 "발에 닿은 손" 오염은 못 막는다
SKIN_CLASS_IDS = frozenset({2, 3})
SELFIE_MULTICLASS_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
def _default_skin_model_path() -> Path:
    """PyInstaller로 얼린(frozen) 상태에서도 모델 파일을 찾는다.
    """
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "data" / "models" / "selfie_multiclass_256x256.tflite"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parents[2] / "data" / "models" / "selfie_multiclass_256x256.tflite"


DEFAULT_SKIN_MODEL_PATH = _default_skin_model_path()


def load_skin_segmenter(model_path: Path = DEFAULT_SKIN_MODEL_PATH):
    """MediaPipe Selfie Multiclass 세그멘터를 로드한다. 모델 파일이 없으면 내려받는다."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not model_path.is_file():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[안내] 피부 정제 모델이 없어 내려받습니다: {model_path}")
        urllib.request.urlretrieve(SELFIE_MULTICLASS_URL, model_path)

    options = vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_category_mask=True,
    )
    return vision.ImageSegmenter.create_from_options(options)


def skin_only_mask(
    segmenter, bgr_image: np.ndarray, *, erode: int = 8,
    rotations: tuple[int, ...] = (0,), min_agree: int = 1,
) -> np.ndarray:
    """이미지에서 "피부만" 바이너리 마스크(0/255)를 만든다.
    경계에서 `erode`px만큼 안쪽으로 깎아 옷과 피부의 경계선을 미리 제외한다.

    Args:
        rotations: 이미지를 90도씩 몇 번 돌려 판정할지의 목록. 이 모델은 똑바로
            선 인물 사진으로 학습돼, 거꾸로/옆으로 놓인 발은 통째로 "옷"으로
            판정하는 일이 잦다.
        min_agree: `rotations` 중 이만큼 이상이 피부로 본 픽셀만 피부로 친다.
    """
    import mediapipe as mp

    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    n_skin = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for k in rotations:
        rotated = np.ascontiguousarray(np.rot90(rgb, k))
        result = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rotated))
        cat_mask = np.asarray(result.category_mask.numpy_view()).reshape(rotated.shape[:2])
        n_skin += np.rot90(np.isin(cat_mask, list(SKIN_CLASS_IDS)), -k)
    skin = (n_skin >= min(min_agree, len(rotations))).astype(np.uint8) * 255
    if erode > 0:
        kernel = np.ones((erode, erode), np.uint8)
        skin = cv2.erode(skin, kernel)
    return skin
