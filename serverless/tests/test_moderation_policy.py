"""The moderation policy: scores in, a verdict out (serverless/moderation_policy.py)."""

from moderation_policy import ImageScores, frames_verdict, image_verdict


def test_clean_image_is_allowed():
    assert image_verdict(ImageScores(nsfw=0.0245, face_child=[0.06])).verdict == "allow"


def test_nsfw_blocks_at_the_line():
    assert image_verdict(ImageScores(nsfw=0.5)).verdict == "block"
    assert image_verdict(ImageScores(nsfw=0.49)).verdict == "allow"


def test_a_young_face_alone_is_reviewed_not_blocked():
    # CLIP rated fictional adults on the site up to 0.894 "child": blocking on it would refuse adults.
    verdict = image_verdict(ImageScores(nsfw=0.01, face_child=[0.894]))
    assert verdict.verdict == "review"


def test_a_young_face_lowers_the_nsfw_line():
    assert image_verdict(ImageScores(nsfw=0.25, face_child=[0.9])).verdict == "block"
    assert image_verdict(ImageScores(nsfw=0.25, face_child=[0.1])).verdict == "allow"


def test_the_worst_frame_decides_a_clip():
    frames = [ImageScores(nsfw=0.01), ImageScores(nsfw=0.7), ImageScores(nsfw=0.02)]
    verdict = frames_verdict(frames)
    assert verdict.verdict == "block"
    assert verdict.scores["nsfw"] == 0.7
    assert verdict.scores["frames"] == 3


def test_a_clip_with_no_frames_to_check_is_not_delivered():
    assert frames_verdict([]).verdict == "block"
