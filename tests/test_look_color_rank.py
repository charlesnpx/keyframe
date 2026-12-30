"""Competition for the final image in a bounded source lookup."""
from PIL import Image
import pytest

from keyframe.look import _rank


@pytest.mark.parametrize("green", [114, 112, 110])  # Brightness change of 9, 10, 11.
@pytest.mark.parametrize("rival_green, winner", [(85, 0.5), (255, 1.0)])
def test_color_competition_at_brightness_threshold(tmp_path, green, rival_green, winner):
    # Red changes by 253 at t=0.5. The next transition is either weaker (50)
    # or stronger (149) than its weighted score of 126.5.
    samples = []
    for i, rgb in enumerate(((0, green, 0), (253, 0, 0), (253, rival_green, 0))):
        path = tmp_path / f"sample{i}.png"
        Image.new("RGB", (320, 176), rgb).save(path)
        samples.append((i / 2, path))

    chosen, omitted, small = _rank(samples, limit=2)
    assert [t for t, _ in chosen] == [0.0, winner]
    assert omitted == [1.5 - winner]
    assert small == []
