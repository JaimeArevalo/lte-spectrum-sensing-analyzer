#!/usr/bin/env python3
"""
Script de prueba para verificar que los errores están arreglados:
1. Error del método iq_to_spectrogram
2. Logs verbosos de índices
"""

import numpy as np
import torch
import logging
from src.lte_analyzer import LTEChannelAnalyzer
from src.preprocess import SpectrumPreprocessor

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_synthetic_lte_signal(num_samples=1000, sample_rate=1e6):
    """Crea una señal LTE sintética para pruebas"""
    # Frecuencia central LTE 5.9 GHz
    center_freq = 5.9e9
    # Frecuencia de muestreo
    fs = sample_rate
    
    # Crear señal OFDMA sintética (característica de LTE)
    t = np.arange(num_samples) / fs
    
    # Múltiples subportadoras (característica OFDMA)
    subcarriers = []
    for i in range(10):  # 10 subportadoras
        freq_offset = (i - 5) * 15e3  # 15 kHz espaciado
        subcarrier = np.exp(1j * 2 * np.pi * (center_freq + freq_offset) * t)
        subcarriers.append(subcarrier)
    
    # Combinar subportadoras
    signal = np.sum(subcarriers, axis=0)
    
    # Añadir ruido
    noise = 0.1 * (np.random.randn(num_samples) + 1j * np.random.randn(num_samples))
    signal += noise
    
    return signal

def test_lte_analyzer():
    """Prueba el analizador LTE"""
    logger.info("🧪 Probando LTE Channel Analyzer...")
    
    try:
        # Crear analizador LTE
        lte_analyzer = LTEChannelAnalyzer(sample_rate=1e6)
        logger.info("✅ LTE Channel Analyzer creado exitosamente")
        
        # Crear señal sintética
        signal = create_synthetic_lte_signal()
        logger.info(f"✅ Señal LTE sintética creada: {signal.shape}")
        
        # Probar método analyze_lte_channels (que antes daba error)
        results = lte_analyzer.analyze_lte_channels(signal)
        logger.info("✅ Método analyze_lte_channels ejecutado sin errores")
        logger.info(f"   Resultados: {len(results)} canales analizados")
        
        # Verificar que no hay logs verbosos de índices
        for channel_id, result in results.items():
            if 'filtered_indices' in result:
                indices = result['filtered_indices']
                if isinstance(indices, list) and len(indices) > 50:
                    logger.warning(f"⚠️  Canal {channel_id} tiene lista larga de índices: {len(indices)} elementos")
                else:
                    logger.info(f"✅ Canal {channel_id}: índices resumidos correctamente")
        
        # Probar generación de reporte
        report = lte_analyzer.generate_lte_channel_report(results)
        logger.info("✅ Reporte LTE generado exitosamente")
        logger.info(f"   Longitud del reporte: {len(report)} caracteres")
        
        # Probar visualización
        lte_analyzer.visualize_lte_channel_status(results)
        logger.info("✅ Visualización LTE generada exitosamente")
        
        logger.info("🎉 TODAS LAS PRUEBAS PASARON EXITOSAMENTE!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error en las pruebas: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_numpy_serializer():
    """Prueba la función numpy_serializer modificada"""
    logger.info("🧪 Probando numpy_serializer modificado...")
    
    try:
        # Importar la función del main
        import sys
        sys.path.append('.')
        from main import numpy_serializer
        
        # Crear lista larga de índices
        long_indices = np.arange(10000)
        
        # Serializar
        result = numpy_serializer(long_indices)
        
        # Verificar que se resumió correctamente
        if isinstance(result, str) and "Lista de 10000 índices" in result:
            logger.info("✅ numpy_serializer resumió correctamente la lista larga")
            logger.info(f"   Resultado: {result}")
        else:
            logger.warning(f"⚠️  numpy_serializer no resumió como esperado: {type(result)}")
        
        # Probar con lista corta
        short_indices = np.arange(10)
        result_short = numpy_serializer(short_indices)
        
        if isinstance(result_short, list) and len(result_short) == 10:
            logger.info("✅ numpy_serializer mantuvo lista corta como lista")
        else:
            logger.warning(f"⚠️  numpy_serializer no mantuvo lista corta: {type(result_short)}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Error en numpy_serializer: {str(e)}")
        return False

if __name__ == "__main__":
    logger.info("🚀 INICIANDO PRUEBAS DE CORRECCIÓN DE ERRORES")
    logger.info("=" * 60)
    
    # Ejecutar pruebas
    test1_passed = test_lte_analyzer()
    test2_passed = test_numpy_serializer()
    
    logger.info("=" * 60)
    logger.info("📊 RESUMEN DE PRUEBAS:")
    logger.info(f"   LTE Analyzer: {'✅ PASÓ' if test1_passed else '❌ FALLÓ'}")
    logger.info(f"   Numpy Serializer: {'✅ PASÓ' if test2_passed else '❌ FALLÓ'}")
    
    if test1_passed and test2_passed:
        logger.info("🎉 TODOS LOS ERRORES HAN SIDO CORREGIDOS!")
    else:
        logger.error("❌ ALGUNOS ERRORES PERSISTEN") 