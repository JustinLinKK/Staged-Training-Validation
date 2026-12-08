from preflight import check_source


def test_convnext_fallback_img_size_gets_nonblocking_warning():
    source = '''
import timm
FALLBACK_BACKBONE = "convnext_tiny"
def build_model():
    return timm.create_model(FALLBACK_BACKBONE, pretrained=False, num_classes=0, img_size=224)
'''
    report = check_source(source)
    assert report["admitted"] is True
    assert any(item["code"] == "possible_timm_convnext_img_size" for item in report.get("warnings", []))


def test_unrelated_or_unknown_backbone_does_not_get_convnext_warning():
    for source in (
        'import timm\ntimm.create_model("vit_base_patch16_224", img_size=224)',
        'import timm\ntimm.create_model(model_name, img_size=224)',
        'import timm\ntimm.create_model("convnext_tiny", pretrained=False)',
        'import timm\nMODEL = "convnext_tiny"\ndef run(MODEL):\n    return timm.create_model(MODEL, img_size=224)',
        'import timm\ntimm = object()\ntimm.create_model("convnext_tiny", img_size=224)',
    ):
        report = check_source(source)
        assert not any(item["code"] == "possible_timm_convnext_img_size" for item in report.get("warnings", []))
