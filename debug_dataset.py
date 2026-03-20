#!/usr/bin/env python3
"""
Script de diagnóstico para entender la estructura del dataset HDF5.
"""

import h5py
import numpy as np

def debug_hdf5_structure(file_path):
    """Analiza la estructura completa del archivo HDF5."""
    print(f"🔍 Analizando archivo: {file_path}")
    print("="*60)
    
    with h5py.File(file_path, 'r') as f:
        print(f"📁 Estructura del archivo HDF5:")
        print(f"   Tamaño del archivo: {f.id.get_filesize() / (1024**3):.2f} GB")
        
        def print_structure(name, obj):
            indent = "  " * name.count('/')
            if hasattr(obj, 'shape'):
                print(f"{indent}📊 {name}: {type(obj).__name__}")
                print(f"{indent}    Forma: {obj.shape}")
                print(f"{indent}    Tipo: {obj.dtype}")
                print(f"{indent}    Tamaño: {obj.size * obj.dtype.itemsize / (1024**2):.2f} MB")
            else:
                print(f"{indent}📁 {name}: {type(obj).__name__}")
        
        f.visititems(print_structure)
        
        print("\n" + "="*60)
        print("🔍 Análisis detallado de las primeras claves:")
        
        # Analizar las primeras 5 claves en detalle
        count = 0
        for name, obj in f.items():
            if count >= 5:
                break
            if hasattr(obj, 'shape'):
                print(f"\n📊 Clave: {name}")
                print(f"   Tipo: {type(obj)}")
                print(f"   Forma: {obj.shape}")
                print(f"   Tipo de datos: {obj.dtype}")
                
                # Mostrar algunos valores de ejemplo
                try:
                    sample_data = obj[:min(3, obj.shape[0])]
                    print(f"   Muestra de datos: {sample_data}")
                    
                    # Si es un array 1D, mostrar estadísticas
                    if len(obj.shape) == 1:
                        print(f"   Min: {np.min(obj):.6f}")
                        print(f"   Max: {np.max(obj):.6f}")
                        print(f"   Mean: {np.mean(obj):.6f}")
                        print(f"   Std: {np.std(obj):.6f}")
                        
                except Exception as e:
                    print(f"   Error al leer datos: {e}")
                
                count += 1

if __name__ == "__main__":
    dataset_path = "/Users/felixsuarez/Downloads/dataset_unificado.hdf5"
    debug_hdf5_structure(dataset_path) 