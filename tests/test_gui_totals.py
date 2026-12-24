"""Exercise GUI counting actions without a camera, model, or desktop window."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app import MoneyCounter
from data_prep import LabelMap
from interface import Interface


class GuiTotalsTests(unittest.TestCase):
    def setUp(self):
        self.gui = Interface.__new__(Interface)
        self.gui.counter = MoneyCounter(require_confirmation=True)
        self.gui.pending_note = None
        self.gui.last = None
        self.gui.capture = None
        self.gui.root = Mock()
        self.gui.voice = Mock()
        for name in ('value', 'confidence', 'status', 'camera_state', 'source'):
            setattr(self.gui, name, Mock())
        self.gui.amounts = {'USD': Mock(), 'LBP': Mock()}
        self.gui.predictor = Mock()
        self.gui.predictor.labels = LabelMap()
        self.gui.pause = Mock()
        self.gui.stop_camera = Mock()
        self.gui.draw = Mock()
        self.gui.clear_display = Mock()

    def upload_result(self, prediction):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'photo.png'
            Image.new('RGB', (8, 8)).save(path)
            self.gui.predictor.predict.return_value = prediction
            with patch('interface.filedialog.askopenfilename', return_value=str(path)):
                self.gui.upload()

    def test_uploaded_photo_adds_only_on_confirmation_and_only_once(self):
        self.upload_result(('USD_10', 0.99))
        self.assertEqual(self.gui.counter.totals(), {'USD': 0, 'LBP': 0})
        self.gui.confirm()
        self.gui.confirm()
        self.assertEqual(self.gui.counter.totals(), {'USD': 10, 'LBP': 0})
        self.gui.amounts['USD'].config.assert_called_with(text='10 USD')
        self.gui.voice.send.assert_called_once_with('note', 'USD', 10)

    def test_camera_result_and_photo_accumulate_in_separate_currencies(self):
        self.gui.show_note(('USD', 50), 0.95, False)
        self.gui.confirm()
        self.upload_result(('LBP_100000', 0.98))
        self.gui.confirm()
        self.gui.show_note(('USD', 10), 0.96, False)
        self.gui.confirm()
        self.assertEqual(self.gui.counter.totals(), {'USD': 60, 'LBP': 100000})
        self.gui.amounts['LBP'].config.assert_called_with(text='100,000 LBP')

    def test_uncertain_or_empty_photo_clears_previous_pending_result(self):
        for prediction in ((None, 0.2), ('NO_BANKNOTE', 0.99)):
            with self.subTest(prediction=prediction):
                self.gui.show_note(('USD', 50), 0.95, False)
                self.upload_result(prediction)
                self.gui.confirm()
                self.assertEqual(self.gui.counter.totals(), {'USD': 0, 'LBP': 0})

    def test_failed_photo_prediction_cannot_count_previous_result(self):
        self.gui.show_note(('USD', 50), 0.95, False)
        self.gui.predictor.predict.side_effect = RuntimeError('Simulated failure')
        self.upload_result(('USD_10', 0.99))
        self.gui.confirm()
        self.assertEqual(self.gui.counter.totals(), {'USD': 0, 'LBP': 0})

    def test_reset_discards_pending_result_and_clears_totals(self):
        self.gui.show_note(('USD', 50), 0.95, False)
        self.gui.confirm()
        self.gui.show_note(('LBP', 5000), 0.95, False)
        with patch('interface.messagebox.askyesno', return_value=True):
            self.gui.reset()
        self.gui.confirm()
        self.assertEqual(self.gui.counter.totals(), {'USD': 0, 'LBP': 0})
        self.assertIsNone(self.gui.pending_note)


if __name__ == '__main__':
    unittest.main()
