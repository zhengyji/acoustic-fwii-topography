"""Small checks that run without the third-party model or the C++ backend."""
import unittest
import numpy as np
from gathers import filtered, spectrum
from paper import EXPERIMENTS, configuration
from topopml5.multiscale_spec import validate_multiscale


class PaperTests(unittest.TestCase):
    def test_acquisitions(self):
        for name in EXPERIMENTS:
            a = configuration(name, 'FS')
            b = configuration(name, 'AB')
            self.assertEqual(a['source_x_m'], b['source_x_m'])
            self.assertEqual(a['receiver_counts'], b['receiver_counts'])
            if name == 'spectra':
                self.assertEqual(a['receiver_counts'], [833]*3)
                continue
            self.assertEqual(a['initial_reflectivity'], 'zero')
            validate_multiscale(a['multiscale'])
            if name.startswith('short-'):
                self.assertEqual(a['max_abs_offset_m'], 510.)
                self.assertEqual(max(a['receiver_counts']), 69)
                self.assertEqual(a['source_x_m'], configuration('full-smoothed', 'FS')['source_x_m'])
            else:
                self.assertEqual(a['receiver_counts'], [1668]*a['nshots'])

    def test_bands(self):
        direct = configuration('short-direct', 'AB')['multiscale']['stages']
        bands = configuration('short-multiscale', 'FS')['multiscale']['stages']
        self.assertEqual([s['maxiter'] for s in bands], [10]*5)
        self.assertEqual(direct[0]['time_filter'], bands[-1]['time_filter'])
        self.assertEqual([(s['time_filter']['pass_hz'], s['time_filter']['stop_hz']) for s in bands[:-1]],
                         [(5, 8), (8, 12), (12, 18), (18, 26)])

    def test_frequency_processing(self):
        t = np.arange(12001)*0.0005
        a = (np.cos(2*np.pi*10*t) + np.cos(2*np.pi*30*t))[:, None]
        initial = spectrum(a, .0005)[-1]
        self.assertAlmostEqual(initial, 20., places=2)
        self.assertLess(spectrum(filtered(a, .0005, True), .0005)[-1], initial)
        self.assertGreater(spectrum(filtered(a, .0005, False), .0005)[-1], initial)


if __name__ == '__main__':
    unittest.main()
