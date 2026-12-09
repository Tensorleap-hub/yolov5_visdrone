import cv2
import torch
import textwrap
from collections import OrderedDict
import numpy as np
from config import cfg
from typing import List

from utils.loss import ComputeLoss
from utils.metrics import box_iou
from code_loader import leap_binder
from utils.dataloaders import create_dataloader
from utils.general import check_dataset, colorstr
from leap_utils import compute_precision_recall_f1_fp_tp_fn
from code_loader.contract.responsedataclasses import BoundingBox
from code_loader.visualizers.default_visualizers import LeapImage
from utils.general import non_max_suppression, xyxy2xywh, xywh2xyxy
from code_loader.contract.enums import LeapDataType, MetricDirection, ConfusionMatrixValue
from code_loader.contract.visualizer_classes import LeapImageWithBBox
from code_loader.contract.datasetclasses import PreprocessResponse, SamplePreprocessResponse, ConfusionMatrixElement
from code_loader.inner_leap_binder.leapbinder_decorators import (
    tensorleap_preprocess, tensorleap_gt_encoder, tensorleap_input_encoder, tensorleap_custom_metric,
    tensorleap_metadata, tensorleap_custom_loss, tensorleap_custom_visualizer
)
from leap_utils import load_model, compute_iou, compute_accuracy
from leap_config import CONFIG, DATA_CONFIG, abs_path_from_root


# ------------------------------
# Preprocessing and Encoders
# ------------------------------

@tensorleap_preprocess()
def preprocess_func_leap() -> List[PreprocessResponse]:
    """
    Loads datasets for 'train', 'val', and 'test' splits and wraps them in PreprocessResponse objects.

    Returns:
        List[PreprocessResponse]: List of datasets prepared for further processing.
    """
    data_yaml_path = abs_path_from_root(CONFIG["data_yaml_path"])
    data = check_dataset(data_yaml_path, autodownload=True)

    responses = []
    for split in ['train', 'val', 'test']:
        _, dataset = create_dataloader(
                data[split],
                imgsz = CONFIG["image_size"],
                batch_size=1,
                stride=32,
                single_cls=False,
                rect=False,
                workers=1,
                prefix=colorstr(f"{split}: "),
                shuffle=False,
            )

        # Research (Tom 2026-12-09): RESEARCH_REPEAT dummy ids per image so a run lasts 15-30 min; id i is image
        # i % len(dataset); repeats > 0 get seeded noise in the input encoder (_research_base_idx, _research_noise).
        responses.append(PreprocessResponse(data=dataset, length=(len(dataset)) * RESEARCH_REPEAT))
    return responses

# The input encoder and the metadata of one sample both need the decoded, resized and
# letterboxed image. Tensorleap runs a sample's encoders and metadata together in one
# process, so a tiny cache keyed by the image file lets the second one skip the decode.
# The cached tensors are never modified in place.
_SAMPLE_CACHE_SIZE = 2
_sample_cache = OrderedDict()

RESEARCH_REPEAT = max(1, int(CONFIG.get("research_repeat", 1)))


def _research_base_idx(idx: int, preprocess: PreprocessResponse) -> int:
    """Research: the real image index of a (possibly repeated) sample id."""
    return int(idx) % len(preprocess.data)


_RESEARCH_NOISE_STRIDE = 4099
_research_noise_buf = None


def _research_noise(image_u8: np.ndarray, idx: int, preprocess: PreprocessResponse) -> np.ndarray:
    """Research: a repeated id (repeat r > 0) gets seeded uint8 noise of 0-2 levels, saturated, so repeats differ
    but stay 8-bit images; repeat 0 is the original sample. One seeded buffer per process; repeat r reads it at
    offset r * _RESEARCH_NOISE_STRIDE (no per-sample generation)."""
    global _research_noise_buf
    rep = int(idx) // len(preprocess.data)
    if rep == 0:
        return image_u8
    flat = np.ascontiguousarray(image_u8).reshape(-1, image_u8.shape[-1])   # 2-D for OpenCV (CHW has >512 "channels")
    need = flat.size + RESEARCH_REPEAT * _RESEARCH_NOISE_STRIDE
    if _research_noise_buf is None or _research_noise_buf.size < need:
        _research_noise_buf = np.random.default_rng(12345).integers(0, 3, need, dtype=np.uint8)
    off = rep * _RESEARCH_NOISE_STRIDE
    noise = _research_noise_buf[off:off + flat.size].reshape(flat.shape)
    return cv2.add(flat, noise).reshape(image_u8.shape)


def _load_sample(idx: int, preprocess: PreprocessResponse):
    dataset = preprocess.data
    idx = _research_base_idx(idx, preprocess)
    key = dataset.im_files[idx]
    sample = _sample_cache.get(key)
    if sample is None:
        sample = dataset[idx]
        _sample_cache[key] = sample
        if len(_sample_cache) > _SAMPLE_CACHE_SIZE:
            _sample_cache.popitem(last=False)
    else:
        _sample_cache.move_to_end(key)
    return sample


@tensorleap_input_encoder('image', channel_dim=1)
def input_encoder(idx: int, preprocess: PreprocessResponse) -> np.ndarray:
    """
    Retrieves and normalizes an image from the dataset.

    Args:
        idx (int): Index of the image.
        preprocess (PreprocessResponse): Dataset wrapper.

    Returns:
        np.ndarray: Normalized image array.
    """
    image = _research_noise(_load_sample(idx, preprocess)[0].numpy(), idx, preprocess).astype(np.float32)/255
    return image


@tensorleap_gt_encoder('classes')
def gt_encoder(idx: int, preprocessing: PreprocessResponse) -> np.ndarray:
    """
    Extracts and adjusts bounding boxes for the specified image index.

    Args:
        idx (int): Image index.
        preprocessing (PreprocessResponse): Dataset wrapper with labels and shapes.

    Returns:
        np.ndarray: Array of adjusted bounding boxes in [cls, x, y, w, h] format.
    """
    mask = preprocessing.data.batch==_research_base_idx(idx, preprocessing)
    img_size = preprocessing.data.img_size
    labels_arr = []
    for i, is_selected in enumerate(mask):
        if not is_selected:
            continue
        labels = preprocessing.data.labels[i] # shape: [N, 5] (label, x, y, w, h)

        cls = np.expand_dims(labels[:,0], axis=1)
        x = np.expand_dims(labels[:,1], axis=1)
        y = np.expand_dims(labels[:,2], axis=1)
        w = np.expand_dims(labels[:, 3], axis=1)
        h = np.expand_dims(labels[:,4], axis=1)

        if not preprocessing.data.rect:
            # Get the original width and height of the image at index i
            original_w, original_h = preprocessing.data.shapes[i]
            # Calculate the new image height after resizing the width to img_size
            if original_w > original_h:
                new_h = original_h * img_size / original_w
                # Compute the padding size required to make the final image square (only vertical padding is considered)
                pad_size = img_size - new_h
                # Adjust the vertical coordinate y to account for resizing and vertical padding
                y = y * new_h + pad_size / 2 # scale y to new height and add half of the total vertical padding
                y = y / img_size             # normalize y to the range [0, 1]
                # Scale the height h based on the resized image height and normalize it
                h = h * new_h / img_size
            else:
                new_w = original_w * img_size / original_h
                pad_size = img_size - new_w
                # Adjust the horizontal coordinate x to account for resizing and horizontal padding
                x = x * new_w + pad_size / 2 # scale x to new height and add half of the total horizontal padding
                x = x / img_size # normalize x to the range [0, 1]
                # Scale the width w based on the resized image height and normalize it
                w = w * new_w / img_size

        adjusted = np.concatenate([cls, x, y, w, h], axis=1)

        max_num_of_objs = CONFIG["max_num_of_objects"]
        if adjusted.shape[0] < max_num_of_objs:
            pad_rows = max_num_of_objs - adjusted.shape[0]
            pad = np.full((pad_rows, adjusted.shape[1]), -1)  # Create padding rows filled with -1
            adjusted = np.vstack([adjusted, pad])
        elif labels.shape[0] > max_num_of_objs:
            adjusted = adjusted[:max_num_of_objs, :]

        labels_arr.append(adjusted)

    return np.array(labels_arr,dtype=np.float32).squeeze(0)

# ------------------------------
# Metadata
# ------------------------------

@tensorleap_metadata('metadata')
def sample_metadata(idx: int, preprocessing: PreprocessResponse) -> dict:
    """
    Computes the sample's metadata.

    Args:
        idx (int): Index of the image.
        preprocessing (PreprocessResponse): Dataset wrapper.

    Returns:
        dict: Dictionary with metadata values.
    """
    sample = _load_sample(idx, preprocessing)
    image = (sample[0].numpy().transpose(1,2,0)*255).astype(np.uint8)
    gt = sample[1].numpy()

    if gt.shape[0] != 0:
        gt_class = gt[:, 1]
        gt_bbox = gt[:,2:]
        bbox_areas = gt_bbox[:,2]*gt_bbox[:,3]
    else:
        gt_class, bbox_areas = np.array([]), np.array([])

    unique_classes, counts = np.unique(gt_class, return_counts=True)

    metadata_dict = {}

    laplacian = cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F) # Compute Laplacian variance
    sharpness = laplacian.var()
    metadata_dict.update({
        "image_sharpness": float(sharpness),
        "# of objects": gt.shape[0],
        "# of unique objects": len(unique_classes),
        "bbox area mean": float(bbox_areas.mean()),
        "bbox area median": float(np.median(bbox_areas)),
        "bbox area min": float(bbox_areas.min() if len(bbox_areas) > 0 else np.nan),
        "bbox area max": float(bbox_areas.max() if len(bbox_areas) > 0 else np.nan),
        "bbox area var": float(bbox_areas.var()),
    })
    return metadata_dict

# ------------------------------
# Custom Loss
# ------------------------------
def yolov5_loss_factory(num_anchors):
    # Build predictions list
    preds_list = ', '.join([f'pred{i}' for i in range(num_anchors)])
    all_args = f'{preds_list}, gt, demo_pred'

    # Dynamically generate function code
    fn_code = f'''
    @tensorleap_custom_loss("yolov5_loss")
    def yolov5_loss({all_args}):
        # ComputeLoss sums the batch into one value, so score each sample on its own
        # and return one loss per sample (a batch of 1 gives the same value as before).
        preds = [torch.from_numpy(p.astype(np.float32)) for p in [{preds_list}]]
        losses = []
        for b in range(gt.shape[0]):
            gt_b = gt[b]
            mask = ~(gt_b == -1).any(axis=1)
            # Filter out padding rows
            gt_b = gt_b[mask]
            gt_torch = torch.from_numpy(gt_b.astype(np.float32))
            gt_torch = torch.cat([torch.zeros_like(gt_torch[:, 1]).unsqueeze(1), gt_torch], dim=1)
            loss = yolov5_loss_compute([p[b:b + 1] for p in preds], gt_torch)[0]
            losses.append(loss.numpy())
        return np.concatenate(losses)
    '''
    local_ns = {}
    exec(textwrap.dedent(fn_code), globals(), local_ns)
    return local_ns['yolov5_loss']

# ------------------------------
# Visualizers
# ------------------------------

@tensorleap_custom_visualizer('image_visualizer', LeapDataType.Image)
def image_visualizer(image: np.ndarray) -> LeapImage:
    """
    Returns a LeapImage for visualization.

    Args:
        image (np.ndarray): Input image array.

    Returns:
        LeapImage: Visualizable image object.
    """
    image = image.squeeze(0)
    image = image.transpose(1,2,0) # LeapImage visualizer expects inputs as channel last.
    return LeapImage((image*255).astype(np.uint8), compress=False)


@tensorleap_custom_visualizer("bb_gt_decoder", LeapDataType.ImageWithBBox)
def gt_bb_decoder(image: np.ndarray, bb_gt: np.ndarray) -> LeapImageWithBBox:
    """
    Overlays ground truth bounding boxes on the image.

    Args:
        image (np.ndarray): Input image.
        bb_gt (np.ndarray): Ground truth bounding boxes.

    Returns:
        LeapImageWithBBox: Image with bounding boxes drawn.
    """
    image = image.squeeze(0)
    image = image.transpose(1, 2, 0)  # LeapImageWithBBox visualizer expects inputs as channel last.
    image = (image*255).astype(np.uint8)

    bb_gt = bb_gt.squeeze(0)
    mask = ~(bb_gt == -1).any(axis=1)
    # Filter out padding rows
    bb_gt = bb_gt[mask]

    bboxes = [
        BoundingBox(
            x=bbx[1],
            y=bbx[2],
            width=bbx[3],
            height=bbx[4],
            confidence=1.,
            label=cfg["names"][int(bbx[0])] if not np.isnan(bbx[0]) else 'Unknown Class'
        )
        for bbx in bb_gt
    ]
    return LeapImageWithBBox(data=image, bounding_boxes=bboxes)

@tensorleap_custom_visualizer("bb_decoder", LeapDataType.ImageWithBBox)
def bb_decoder(image: np.ndarray, predictions: np.ndarray) -> LeapImageWithBBox:
    """
    Overlays predicted bounding boxes on the image after NMS and format conversion.

    Args:
        image (np.ndarray): Input image.
        predictions (np.ndarray): Raw prediction tensor.

    Returns:
        LeapImageWithBBox: Image with predicted bounding boxes.
    """
    # Convert raw predictions into xyxy bboxes
    preds = non_max_suppression(torch.from_numpy(predictions.astype(np.float32)))[0].numpy()
    preds = xyxy2xywh(preds)

    image = image.squeeze(0)
    image = image.transpose(1, 2, 0)  # LeapImageWithBBox visualizer expects inputs as channel last.
    image = (image * 255).astype(np.uint8)
    h, w, _ = image.shape

    bboxes = [
        BoundingBox(
            x=pred[0]/w,
            y=pred[1]/h,
            width=pred[2]/w,
            height=pred[3]/h,
            confidence=pred[4],
            label=cfg["names"][int(pred[5])] if not np.isnan(pred[5]) else 'Unknown Class'
        )
        for pred in preds
    ]
    return LeapImageWithBBox(data=image, bounding_boxes=bboxes)

# ------------------------------
# Custom Metrics
# ------------------------------

@tensorleap_custom_metric(name="per_sample_metrics", direction={
            "precision": MetricDirection.Upward,
            "recall": MetricDirection.Upward,
            "f1": MetricDirection.Upward,
            "FP": MetricDirection.Downward,
            "TP": MetricDirection.Upward,
            "FN": MetricDirection.Downward,
            "iou": MetricDirection.Upward,
            "accuracy": MetricDirection.Upward,
        })
def get_per_sample_metrics(y_preds: np.ndarray, targets: np.ndarray):
    """
    Calculates metrics per sample on the model's prediction

    Args:
        y_pred (np.ndarray): Prediction from model.
        targets (np.ndarray): Ground truth.

    Returns:
        dict: Dictionary with metric values.
    """

    def _update_metrics(metrics, precision, recall, f1, fp, tp, fn, iou, accuracy):

        metrics["precision"] = np.concatenate([metrics["precision"], np.array([precision], dtype=np.float32)])
        metrics["recall"] = np.concatenate([metrics["recall"], np.array([recall], dtype=np.float32)])
        metrics["f1"] = np.concatenate([metrics["f1"], np.array([f1], dtype=np.float32)])
        metrics["FP"] = np.concatenate([metrics["FP"], np.array([fp], dtype=np.int32)])
        metrics["TP"] = np.concatenate([metrics["TP"], np.array([tp], dtype=np.int32)])
        metrics["FN"] = np.concatenate([metrics["FN"], np.array([fn], dtype=np.int32)])
        metrics["iou"] = np.concatenate([metrics["iou"], np.array([iou], dtype=np.float32)])
        metrics["accuracy"] = np.concatenate([metrics["accuracy"], np.array([accuracy], dtype=np.float32)])

    metrics = {
            "precision": np.array([], dtype=np.float32),
            "recall": np.array([], dtype=np.float32),
            "f1": np.array([], dtype=np.float32),
            "FP": np.array([], dtype=np.int32),
            "TP": np.array([], dtype=np.int32),
            "FN": np.array([], dtype=np.int32),
            "iou": np.array([], dtype=np.float32),
            "accuracy": np.array([], dtype=np.float32),
        }
    # ponytail: engine ships predictions as float16 (redis fp16 downcast); torch CPU has no Half prod/iou. Drop cast once engine restores dtype.
    preds = non_max_suppression(torch.from_numpy(y_preds.astype(np.float32)))
    for pred, gt in zip(preds, targets):

        mask = ~(gt == -1).any(axis=1)
        # Filter out padding rows
        gt = gt[mask]
        gt = torch.from_numpy(gt.astype(np.float32))


        # NOTE: metric values must stay concrete floats — nan round-trips to None in
        # storage, making the attribute column object-dtype and breaking the platform's
        # np.isnan in the semantic-projection step. Use 0.0/1.0 like master, never nan.
        if gt.shape[0] == 0 and pred.shape[0] == 0:
            _update_metrics(metrics, 1.0, 1.0, 1.0, 0, 0, 0, 1, 1) # Edge case: no objects, nothing to detect -> perfect
            continue

        if pred.shape[0] == 0:
            _update_metrics(metrics, 0.0, 0, 0, 0, 0, gt.shape[0], 0, 0)  # No predictions at all
            continue

        if gt.shape[0] == 0:
            _update_metrics(metrics, 0, 0.0, 0, pred.shape[0], 0, 0, 0, 0) # No GT but has predictions
            continue

        pred_boxes = pred[:, :4] / CONFIG["image_size"] # normalize to be [0,1]
        pred_labels = pred[:, 5]

        gt_boxes = xywh2xyxy(gt[:, 1:])
        gt_labels = gt[:, 0]

        p, r, f1, FP, TP, FN = compute_precision_recall_f1_fp_tp_fn(gt_boxes, pred_boxes, iou_threshold=0.5)
        iou = compute_iou(gt_boxes, pred_boxes)
        acc = compute_accuracy(gt_boxes, gt_labels, pred_boxes, pred_labels)
        _update_metrics(metrics, float(p), float(r), float(f1), int(FP), int(TP), int(FN), float(iou), float(acc))
    return metrics

@tensorleap_custom_metric('Confusion Matrix')
def confusion_matrix_metric(y_preds: np.ndarray, targets: np.ndarray):
    threshold=0.5
    confusion_matrices = []
    preds = non_max_suppression(torch.from_numpy(y_preds.astype(np.float32)))
    for pred, gt in zip(preds, targets):
        confusion_matrix_elements = []

        mask = ~(gt == -1).any(axis=1)
        # Filter out padding rows
        gt = gt[mask]
        gt = torch.from_numpy(gt.astype(np.float32))
        gt_bbox = xywh2xyxy(gt[:, 1:])
        gt_labels = gt[:, 0]

        pred_boxes = pred[:, :4] / CONFIG["image_size"]  # normalize to be [0,1]

        if pred.shape[0] != 0 and gt_bbox.shape[0] != 0:
            ious = box_iou(gt_bbox, pred_boxes).numpy().T
            prediction_detected = np.any((ious > threshold), axis=1)
            max_iou_ind = np.argmax(ious, axis=1)
            for i, prediction in enumerate(prediction_detected):
                gt_idx = int(gt_labels[max_iou_ind[i]])
                class_name = DATA_CONFIG["names"][gt_idx]
                gt_label = f"{class_name}"
                confidence = pred[i, 4]
                if prediction:  # TP
                    confusion_matrix_elements.append(ConfusionMatrixElement(
                        str(gt_label),
                        ConfusionMatrixValue.Positive,
                        float(confidence)
                    ))
                else:  # FP
                    class_name = DATA_CONFIG["names"][int(pred[i,5])]
                    pred_label = f"{class_name}"
                    confusion_matrix_elements.append(ConfusionMatrixElement(
                        str(pred_label),
                        ConfusionMatrixValue.Negative,
                        float(confidence)
                    ))
        else:  # No prediction
            ious = np.zeros((1, gt_labels.shape[0]))
        gts_detected = np.any((ious > threshold), axis=0)
        for k, gt_detection in enumerate(gts_detected):
            label_idx = gt_labels[k]
            if not gt_detection : # FN
                class_name = DATA_CONFIG["names"][int(label_idx)]
                confusion_matrix_elements.append(ConfusionMatrixElement(
                    f"{class_name}",
                    ConfusionMatrixValue.Positive,
                    float(0)
                ))
        if all(~ gts_detected):
            confusion_matrix_elements.append(ConfusionMatrixElement(
                "background",
                ConfusionMatrixValue.Positive,
                float(0)
            ))
        confusion_matrices.append(confusion_matrix_elements)
    return confusion_matrices

# ------------------------------
# Prediction Binding
# ------------------------------
# The model outputs a list of 4 tensors:
# 1. Processed object detection results for visualization
# 2. N raw prediction outputs used for computing loss

# Bind the object detection output for visualization/interpretation
# - This tensor contains bounding box predictions before NMS
# - Shape: (Batch, Prediction scores, Num_BBoxes)
# - Prediction scores contain the following scores:
#   ["x", "y", "w", "h", "obj_conf"] + class names from cfg["names"]
# - 'channel_dim=1' indicates that the prediction scores are arranged along dimension 1
leap_binder.add_prediction(
    name='object detection',
    labels=["x", "y", "w", "h", "obj_conf"] + cfg["names"],
    channel_dim=-1
)

torch_model = load_model(CONFIG["torch_model_weights_name"])
yolov5_loss_compute = ComputeLoss(torch_model)
yolov5_loss = yolov5_loss_factory(yolov5_loss_compute.na)

if __name__ == '__main__':
    leap_binder.check()
