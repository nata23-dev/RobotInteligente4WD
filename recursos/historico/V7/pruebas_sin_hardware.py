"""Comprobaciones puras, sin ESP32. Ejecutar: py pruebas_sin_hardware.py"""
import unittest
from Robot4WD_Unificado import Puente, cargar_config, detectar_colores

class Pruebas(unittest.TestCase):
    def setUp(self):
        self.conf = cargar_config()
        self.puente = Puente(self.conf, simulacion=True)

    def test_simulacion_sin_mover(self):
        x=self.puente.mover('adelante',150)
        self.assertEqual(x['params']['fl'],-1)
        self.assertEqual(x['params']['fr'],1)
        self.assertEqual(x['params']['ms'],150)

    def test_patrones(self):
        for k,p in self.conf['patrones'].items():
            self.assertEqual(len(p),4,k)
            self.assertTrue(all(type(v) is int and -1 <= v <= 1 for v in p))

    def test_limites(self):
        for duracion in (0,49,701,1000):
            with self.assertRaises(ValueError): self.puente.mover('adelante',duracion)
        with self.assertRaises(ValueError):self.puente.servo('garra',34)
        with self.assertRaises(ValueError):self.puente.servo('base',116)
        self.assertTrue(self.puente.servo('garra',35)['ok'])
        self.assertTrue(self.puente.servo('garra',60)['ok'])
        self.assertTrue(self.puente.servo('base',75)['ok'])

    def test_segmentacion_basica(self):
        import cv2
        import numpy as np
        imagen=np.zeros((300,300,3),dtype=np.uint8)
        cv2.rectangle(imagen,(30,40),(100,120),(0,0,255),-1)
        resultado=detectar_colores(imagen)
        self.assertEqual(resultado['rojo'],1)

if __name__=='__main__':unittest.main()
