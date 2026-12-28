"""Person outlines from Mask R-CNN, used for cleaner crops and dashboard highlighting."""
import cv2
import numpy as np

from crosscam.detection import Detection, PersonDetector

BACKGROUND_BGR = (104, 116, 124)


class SilhouetteDetector(PersonDetector):
    """Boxes plus one mask per person, keeping only the part inside each box."""

    def __init__(self, device: str, size: int, confidence: float) -> None:
        super().__init__(device, confidence)
        from torchvision.models.detection import (
            MaskRCNN_ResNet50_FPN_V2_Weights,
            maskrcnn_resnet50_fpn_v2,
        )

        model = maskrcnn_resnet50_fpn_v2(
            weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            min_size=size, max_size=size * 16 // 9,
            box_score_thresh=confidence, box_detections_per_img=40,
        )
        self.model = model.to(self.device).eval()
        self.masks: list[tuple[tuple[int, int, int, int], np.ndarray]] = []

    def predict(self, frame_bgr):
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1].transpose(2, 0, 1))
        image = self._torch.from_numpy(rgb.copy()).float().div(255).to(self.device)
        with self._torch.inference_mode():
            output = self.model([image])[0]
        detections, self.masks = [], []
        for index, label in enumerate(output["labels"].tolist()):
            if label != 1:
                continue
            x1, y1, x2, y2 = (int(v) for v in output["boxes"][index].tolist())
            if x2 <= x1 or y2 <= y1:
                continue
            mask = (output["masks"][index, 0, y1:y2, x1:x2] > 0.5).cpu().numpy()
            self.masks.append(((x1, y1, x2, y2), mask))
            detections.append(Detection((x1, y1, x2, y2), float(output["scores"][index])))
        return detections


def mask_for(masks, box):
    """The mask belonging to this box, or None."""
    return next((mask for other, mask in masks if other == box), None)


def cut_out(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Replace everything outside the person with a neutral color."""
    if mask.shape != crop.shape[:2] or not mask.any():
        return crop
    result = crop.copy()
    result[~mask] = BACKGROUND_BGR
    return result


def polygons(mask: np.ndarray, x: int, y: int) -> list[list[list[int]]]:
    """Outline of the mask in full-frame coordinates."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    simple = (cv2.approxPolyDP(c, 1.5, True)[:, 0] + (x, y) for c in contours)
    return [points.tolist() for points in simple if len(points) >= 3]
