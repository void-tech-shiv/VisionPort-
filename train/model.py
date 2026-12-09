"""Session 17: COCO-pretrained Faster R-CNN with an IDD prediction head."""
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights, FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def build_model(num_classes, pretrained=True, min_size=800, max_size=1333):
    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
                                       trainable_backbone_layers=3, min_size=min_size, max_size=max_size)
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features,num_classes)
    else:
        # Match the pretrained architecture, frozen normalization and trainable layers
        # when restoring an IDD checkpoint, without downloading any weights.
        backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3)
        model = FasterRCNN(backbone, num_classes=num_classes, min_size=min_size, max_size=max_size)
    return model
