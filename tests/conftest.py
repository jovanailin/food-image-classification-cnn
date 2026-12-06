from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def image_folder(tmp_path: Path) -> Path:
    """A small dataset on disk: class 'b' has a bright square, class 'a' does not.
    Mixed sizes and formats, like the real data."""
    rng = np.random.default_rng(0)
    sizes = [(40, 30), (50, 50), (33, 47)]
    for name, n, bright in (("a", 12, False), ("b", 8, True)):
        folder = tmp_path / name
        folder.mkdir()
        for i in range(n):
            h, w = sizes[i % len(sizes)]
            img = rng.integers(0, 80, size=(h, w, 3), dtype=np.uint8)
            if bright:
                img[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 230
            ext = "png" if i % 2 else "jpg"
            Image.fromarray(img).save(folder / f"img_{i:02d}.{ext}")
        (folder / "notes.txt").write_text("not an image")
    return tmp_path
