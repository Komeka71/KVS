from nebula.confidence import UNCERTAIN_THRESHOLD, score_fields


def test_multi_pass_disagreement_lowers_confidence():
    fields = {"total": 10.0}
    agree, _ = score_fields(fields, {"total": 0.95}, {"overall_quality": 0.9}, secondary_fields={"total": 10.0})
    disagree, _ = score_fields(fields, {"total": 0.95}, {"overall_quality": 0.9}, secondary_fields={"total": 12.0})
    assert disagree["total"] < agree["total"]


def test_single_pass_agreement_defaults_neutral():
    conf, uncertain = score_fields({"total": 10.0}, {"total": 0.95}, {"overall_quality": 0.9})
    assert conf["total"] is not None
    assert 0.0 <= conf["total"] <= 1.0
    assert ("total" in uncertain) == (conf["total"] < UNCERTAIN_THRESHOLD)
