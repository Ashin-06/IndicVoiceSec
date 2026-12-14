import numpy as np
import pytest

from indicvoicesec import (
    GroundTruthTurn,
    MultiSpeakerCase,
    MultiSpeakerConfusionBenchmark,
)
from indicvoicesec.eval.multi_speaker_bench import (
    AudioSpeakerAttributor,
    default_multi_speaker_fixtures,
)


def test_low_level_calibration_rejects_enrollment_reuse():
    rng = np.random.default_rng(0)
    enroll = rng.standard_normal(16000).astype(np.float32)
    with pytest.raises(ValueError, match="CALIBRATION_ENROLLMENT_LEAKAGE"):
        AudioSpeakerAttributor.calibrate_threshold([enroll.copy()], [rng.standard_normal(16000)], enroll_audio=enroll)


def test_same_recording_relabelled_with_new_speaker_ids_is_rejected():
    case = default_multi_speaker_fixtures()[0].model_copy(update={"split": "calibration"})
    relabelled = MultiSpeakerCase(
        **{
            **case.model_dump(),
            "case_id": case.case_id + "-copy",
            "split": "test",
            "owner_speaker_id": "renamed_owner",
            "turns": [
                GroundTruthTurn(**{**t.model_dump(), "speaker_id": f"renamed_{i}"}) for i, t in enumerate(case.turns)
            ],
        }
    )
    with pytest.raises(ValueError, match="CALIBRATION_TEST_RECORDING_LEAKAGE"):
        MultiSpeakerConfusionBenchmark().run_calibrated([case], [relabelled])
