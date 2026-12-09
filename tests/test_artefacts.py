import tempfile
import unittest
from pathlib import Path
from optimise.artefacts import inventory
class InventoryTest(unittest.TestCase):
    def test_inventory_excludes_environment(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"model.pt").write_bytes(b"123")
            (root/"model.onnx").write_bytes(b"12")
            (root/".venv").mkdir()
            (root/".venv"/"ignore.pt").write_bytes(b"1")
            rows=inventory(root)
            self.assertEqual({Path(r["path"]).name:r["bytes"] for r in rows},{"model.pt":3,"model.onnx":2})
if __name__=="__main__":
    unittest.main()
