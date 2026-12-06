import numpy as np
import pytest
import torch

from food_cnn import TASKS, build_model, count_parameters
from food_cnn.data import Split
from food_cnn.experiment import train_and_evaluate
from food_cnn.models import Scale, TransferModel
from food_cnn.thesis import TRAINABLE_PARAMETERS
from food_cnn.train import extract_features, make_loader


@pytest.mark.parametrize("task", ["binary", "multiclass"])
@pytest.mark.parametrize("name", ["simple", "deeper", "vgg16"])
def test_parameter_counts_match_the_thesis(task, name):
    model = build_model(name, TASKS[task], pretrained=False)
    assert count_parameters(model) == TRAINABLE_PARAMETERS[task][name]


@pytest.mark.parametrize("task,outputs", [("binary", 1), ("multiclass", 10)])
def test_output_shapes(task, outputs):
    t = TASKS[task]
    x = torch.rand(2, 3, t.image_size, t.image_size)
    for name in ("simple", "deeper"):
        model = build_model(name, t).eval()
        assert model(x).shape == (2, outputs)


def test_vgg16_base_is_frozen_and_stays_in_inference_mode():
    model = build_model("vgg16", TASKS["binary"], pretrained=False)
    assert isinstance(model, TransferModel)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    model.train()
    assert not model.backbone.training and model.head.training
    # 14,714,688 frozen VGG16 parameters, as in the Keras summary
    assert count_parameters(model.backbone, trainable_only=False) == 14_714_688


def test_head_on_stored_features_equals_full_model():
    model = build_model("vgg16", TASKS["multiclass"], pretrained=False).eval()
    x = torch.rand(6, 3, 128, 128)
    y = torch.arange(6) % 10
    feats = extract_features(model.backbone, make_loader(torch.utils.data.TensorDataset(x, y), 4, False),
                             torch.device("cpu"))
    with torch.no_grad():
        torch.testing.assert_close(model.head(feats.tensors[0]), model(x))
    assert torch.equal(feats.tensors[1], y)


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("resnet", TASKS["binary"])


def test_scale_layer_and_raw_pixels_only_for_cnns_from_scratch():
    x = torch.rand(2, 3, 4, 4)
    torch.testing.assert_close(Scale(255.0)(x), 255.0 * x)
    imgs = np.zeros((4, 224, 224, 3), dtype=np.uint8)
    split = Split(imgs, np.array([0, 1, 0, 1]), imgs[:2], np.array([0, 1]), ("sushi", "cheesecake"))
    with pytest.raises(ValueError):
        train_and_evaluate("vgg16", TASKS["binary"], split, epochs=1, device=torch.device("cpu"),
                           raw_pixels=True, pretrained=False, log=None)
