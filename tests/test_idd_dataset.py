import tempfile
import unittest
from pathlib import Path
from PIL import Image
from train.dataset import discover, IDDDataset, detection_collate_fn

class DatasetTest(unittest.TestCase):
    def test_voc_pair_and_tensor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB",(64,48)).save(root/"frame.jpg")
            (root/"frame.xml").write_text(
                "<annotation><filename>frame.jpg</filename><object><name>car</name>"
                "<bndbox><xmin>1</xmin><ymin>2</ymin><xmax>30</xmax><ymax>40</ymax>"
                "</bndbox></object></annotation>",encoding="utf-8")
            records,mapping,stats = discover(root)
            self.assertEqual(stats["matched"],1)
            self.assertEqual(mapping,{"car":1})
            image,target = IDDDataset(records,mapping)[0]
            self.assertEqual(tuple(image.shape),(3,48,64))
            self.assertEqual(target["boxes"].tolist(),[[0.,1.,30.,40.]])
            self.assertEqual(target["labels"].tolist(),[1])
            self.assertEqual(len(detection_collate_fn([(image,target)])[0]),1)

if __name__=="__main__":
    unittest.main()
