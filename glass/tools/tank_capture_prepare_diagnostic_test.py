import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from tank_capture_prepare_diagnostic import project_nearest_z,residual_metrics,contact_sheet

class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.camera={'width':3,'height':2,'fx':1,'fy':1,'cx':0,'cy':0}
        self.image={'qvec':[1,0,0,0],'tvec':[0,0,0]}
    def test_zbuffer_keeps_nearest_and_preserves_unobserved_holes(self):
        z,n=project_nearest_z([[0,0,2],[0,0,1],[2,0,1],[0,0,-1],[100,0,1]],self.camera,self.image)
        np.testing.assert_array_equal(z,[[1,0,1],[0,0,0]])
        self.assertEqual(n,3)
    def test_world_to_camera_translation_and_camera_z(self):
        image={'qvec':[1,0,0,0],'tvec':[-1,-2,-3]}
        z,n=project_nearest_z([[1,2,5],[3,4,5]],self.camera,image)
        self.assertEqual(z[0,0],2)
        self.assertEqual(z[1,1],2)
        self.assertEqual(n,2)
    def test_all_residuals_including_large_outliers_are_kept(self):
        m,valid=residual_metrics(np.array([[1.,5.,100.],[0,1,1]]),np.array([[1.,1.,0.],[2,0,0]]))
        self.assertEqual(m['matchedPixels'],2)
        self.assertAlmostEqual(m['rmseM'],np.sqrt(8))
        self.assertEqual(m['medianAbsoluteResidualM'],2)
        self.assertAlmostEqual(m['coverageOfSensorObserved'],2/3)
        self.assertEqual(valid.sum(),2)
    def test_empty_overlap_is_unmeasured_not_zero_error(self):
        sensor=np.ones((2,3));pred=np.zeros_like(sensor)
        m,common=residual_metrics(pred,sensor)
        self.assertIsNone(m['rmseM']);self.assertEqual(m['coverageOfSensorObserved'],0)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'sheet.png'
            contact_sheet([{'name':'empty.png','metrics':m,'sensor':sensor,'projected':pred,'common':common,'color':Image.new('RGB',(3,2))}],dest)
            self.assertTrue(dest.is_file())
if __name__=='__main__': unittest.main()
