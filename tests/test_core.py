import unittest
import numpy as np
from core.gesture_recognition import calculate_angle, recognize_gesture
from core.time_controller import update_time
from core.scene_manager import fit_frame
from effects.distortion import apply_time_effect
from interface.hud import draw_hud

class Tests(unittest.TestCase):
    def test_gesture(self):
        self.assertAlmostEqual(calculate_angle((0,0,0),(1,0,0),(2,0,0)),180)
        self.assertEqual(recognize_gesture([1,1,0,0]),"PEACE")
    def test_position(self):
        self.assertEqual(update_time(True,False,False,True,0.5,"POSITION",0,1,101,0,0,2,3,.05,30,.03)[0],50)
    def test_locked(self):
        self.assertEqual(update_time(True,True,False,True,1,"POSITION",0,1,101,20,20,2,3,.05,30,.03)[0],20)
    def test_render(self):
        f=fit_frame(np.zeros((40,80,3),np.uint8),(960,540))
        for status,locked,speed in [("FORWARD",False,0),("REVERSE",False,0),("FROZEN",True,0),("FORWARD",False,2),("FROZEN",False,0)]:
            out,name=apply_time_effect(f,[f],0,status,locked,speed)
            self.assertEqual(out.shape,f.shape)
        out=draw_hud(f,0,[("Birds","birds.mp4")],"POSITION","FROZEN",False,0,0,"OFF",0,1,30,True,True,True)
        self.assertEqual(out.shape,f.shape)
        self.assertFalse(f.any())
