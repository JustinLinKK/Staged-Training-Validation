"""Flag a scalar prediction copied across an entire test submission."""

from Preflight_checker.preflight import check_source


SOURCE = '''
if __name__ == "__main__":
    sample_df = read_csv("sample_submission.csv")
    test_img_id = sample_df["image_id"].iloc[0]
    test_img_path = find_test_image(test_img_id)
    pred = predict_test(model, test_img_path)
    submission = sample_df.copy()
    submission["label"] = pred
'''


def test_first_image_scalar_prediction_warns_without_rejection():
    report = check_source(SOURCE)
    assert report["admitted"]
    assert any(w["code"] == "possible_single_test_prediction_broadcast"
               and w["line"] == 8 for w in report.get("warnings", []))


def test_per_image_predictions_and_fallback_constant_do_not_warn():
    for source in (
        SOURCE.replace('test_img_id = sample_df["image_id"].iloc[0]',
                       'test_img_id = sample_df["image_id"]')
              .replace('pred = predict_test(model, test_img_path)',
                       'preds = [predict_test(model, p) for p in test_img_path]')
              .replace('submission["label"] = pred', 'submission["label"] = preds'),
        SOURCE.replace('pred = predict_test(model, test_img_path)', 'pred = majority_label'),
    ):
        assert not any(w["code"] == "possible_single_test_prediction_broadcast"
                       for w in check_source(source).get("warnings", []))
