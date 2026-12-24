"""Tests requiring Torch and its dependencies."""
import unittest
import importlib.util

@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class TensorTests(unittest.TestCase):
    def test_histogram(self):
        import torch
        from models import ColorBaseline
        x = torch.zeros(2,3,8,8)
        hist = ColorBaseline(4).histograms(x).reshape(2,3,4)
        self.assertEqual(tuple(hist.shape), (2,3,4))
        self.assertTrue(torch.allclose(hist.sum(2), torch.ones(2,3)))
        self.assertTrue(torch.all(hist[:,:,0]==1))

    def test_augmentations_preserve_input_and_shape(self):
        import torch
        from augmentations import make_augmentations
        x = torch.rand(3,32,32); before = x.clone()
        y = make_augmentations(1).apply(x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertTrue(torch.equal(x,before))
        self.assertTrue(bool((y>=0).all() and (y<=1).all()))

    def test_confusion(self):
        import torch
        from evaluator import Evaluator
        y=torch.tensor([0,0,1,1]); pred=torch.tensor([0,1,0,1])
        cm=Evaluator().confusion_matrix(y,pred)
        self.assertEqual(int(cm.sum()),4)
        self.assertEqual(int(cm[0,1]),1)
        self.assertEqual(tuple(cm.shape), (12,12))

    def test_image_tensor(self):
        from PIL import Image
        import torch
        from dataset import load_tensor
        x = load_tensor(Image.new("RGB",(30,20),(255,0,0)))
        self.assertEqual(tuple(x.shape),(3,224,224))
        self.assertEqual(x.dtype,torch.float32)
        self.assertEqual(float(x[0,0,0]),1)
        self.assertEqual(float(x[1,0,0]),0)

    def test_threshold_wrong_announcements(self):
        import torch
        from evaluator import Evaluator
        scores=torch.full((3,12), -10.)
        scores[0,0]=10; scores[1,1]=10; scores[2,11]=10
        y=torch.tensor([0,0,11])
        m=Evaluator().confidence_metrics(scores,y,0.8)
        self.assertEqual(m["announced"],2)
        self.assertEqual(m["wrong_announcements"],1)
        self.assertEqual(m["no_note_decisions"],1)

    def test_network_forward_without_download(self):
        if not importlib.util.find_spec("torchvision"):
            self.skipTest("torchvision not installed")
        import torch
        from models import BanknoteNet
        model=BanknoteNet(12,pretrained=False)
        model.eval()
        with torch.no_grad():
            out=model(torch.zeros(2,3,224,224))
        self.assertEqual(tuple(out.shape),(2,12))

    def test_baseline_fit_and_save(self):
        import tempfile
        from pathlib import Path
        import torch
        from torch.utils.data import TensorDataset
        from models import ColorBaseline
        # Synthetic tensors for unit testing only, not banknote results.
        xs = torch.stack([torch.full((3,8,8),(i+.5)/16) for i in range(12)])
        y = torch.arange(12)
        dataset = TensorDataset(xs,y)
        model = ColorBaseline(16)
        model.fit(dataset,dataset)
        self.assertTrue(torch.equal(model.predict(xs),y))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"baseline.pt"
            model.save(path)
            self.assertTrue(torch.equal(ColorBaseline.load(path).predict(xs),y))

    def test_trainer_checkpoint_on_toy_data(self):
        import tempfile
        from pathlib import Path
        import torch
        from torch import nn
        from torch.utils.data import TensorDataset
        from models import Trainer
        torch.manual_seed(0)
        dataset = TensorDataset(torch.rand(8,3,8,8),torch.arange(8)%2)
        network = nn.Sequential(nn.Flatten(), nn.Linear(192,2))
        settings={"epochs":1,"learning_rate":0.01,"batch_size":4,"seed":0}
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"best.pt"
            history=Trainer(network,"cpu",settings,path).fit(dataset,dataset)
            self.assertTrue(path.exists())
            self.assertEqual(len(history),1)
