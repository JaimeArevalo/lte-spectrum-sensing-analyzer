"""
Programa principal para el proyecto de Spectrum Sensing.
Autor: Proyecto Spectrum Sensing
"""

import os
import sys
import argparse
import logging
import numpy as np
import json
import pickle
from datetime import datetime

# Añadir src al path
sys.path.append('src')

from load_data import DatasetLoader
from preprocess import SpectrumPreprocessor, create_sample_visualizations
from model import create_model, model_summary, count_parameters
from train import train_spectrum_sensing_model
from evaluate import evaluate_spectrum_sensing_model, SpectrumSensingEvaluator

def numpy_serializer(obj):
    """Helper function to serialize NumPy types for JSON"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        # Si es una lista larga de índices, resumirla
        if len(obj) > 50 and obj.dtype in [np.int32, np.int64, int]:
            return f"Lista de {len(obj)} índices: [{obj[0]}, {obj[1]}, ..., {obj[-2]}, {obj[-1]}]"
        else:
            return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return str(obj)

# Configuración de logging
def setup_logging(results_dir):
    """Configura el sistema de logging para guardar en results/"""
    log_filename = os.path.join(results_dir, f'spectrum_sensing_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    # Reducir verbosidad de módulos específicos
    logging.getLogger('load_data').setLevel(logging.WARNING)
    
    return log_filename

logger = logging.getLogger(__name__)


def setup_directories():
    """Crea los directorios necesarios si no existen."""
    directories = [
        'data',
        'outputs',
        'outputs/models',
        'outputs/plots',
        'results',           # Nueva carpeta para resultados
        'results/logs',      # Logs específicos
        'results/metrics',   # Métricas en JSON
        'results/confusion_matrices',  # Matrices de confusión
        'results/models',    # Copia de mejores modelos
        'results/plots'      # Plots principales
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Directorio verificado: {directory}")


def save_complete_results(results, model_info, dataset_info, config, results_dir, experiment_name):
    """
    Guarda todos los resultados del experimento en formato JSON y pickle.
    
    Args:
        results: Resultados de evaluación
        model_info: Información del modelo
        dataset_info: Información del dataset
        config: Configuración del experimento
        results_dir: Directorio de resultados
        experiment_name: Nombre del experimento
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Compilar todos los resultados
    complete_results = {
        'experiment_info': {
            'name': experiment_name,
            'timestamp': timestamp,
            'config': config
        },
        'dataset_info': dataset_info,
        'model_info': model_info,
        'evaluation_results': results,
        'summary': {
            'accuracy': results.get('accuracy', 0),
            'precision': results.get('precision', 0),
            'recall': results.get('recall', 0),
            'f1_score': results.get('f1_score', 0),
            'roc_auc': results.get('roc_auc', None),
            'pr_auc': results.get('pr_auc', None),
            'probability_detection': results.get('probability_detection', None),
            'probability_false_alarm': results.get('probability_false_alarm', None),
            'probability_miss': results.get('probability_miss', None)
        }
    }
    
    # Guardar en JSON
    json_path = os.path.join(results_dir, 'metrics', f'{experiment_name}_{timestamp}_complete_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(complete_results, f, indent=2, ensure_ascii=False, default=numpy_serializer)
    
    # Guardar en pickle para preservar tipos de datos complejos
    pickle_path = os.path.join(results_dir, 'metrics', f'{experiment_name}_{timestamp}_complete_results.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump(complete_results, f)
    
    logger.info(f"Resultados completos guardados:")
    logger.info(f"  JSON: {json_path}")
    logger.info(f"  Pickle: {pickle_path}")
    
    return json_path, pickle_path


def save_confusion_matrix_data(confusion_matrix, class_names, results_dir, experiment_name):
    """
    Guarda la matriz de confusión en múltiples formatos.
    
    Args:
        confusion_matrix: Matriz de confusión numpy
        class_names: Nombres de las clases
        results_dir: Directorio de resultados
        experiment_name: Nombre del experimento
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Guardar matriz como JSON
    cm_data = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'class_names': class_names,
        'confusion_matrix': confusion_matrix.tolist(),
        'metrics': {
            'accuracy': np.trace(confusion_matrix) / np.sum(confusion_matrix),
            'precision': confusion_matrix[1, 1] / (confusion_matrix[1, 1] + confusion_matrix[0, 1]) if (confusion_matrix[1, 1] + confusion_matrix[0, 1]) > 0 else 0,
            'recall': confusion_matrix[1, 1] / (confusion_matrix[1, 1] + confusion_matrix[1, 0]) if (confusion_matrix[1, 1] + confusion_matrix[1, 0]) > 0 else 0
        }
    }
    
    cm_path = os.path.join(results_dir, 'confusion_matrices', f'{experiment_name}_{timestamp}_confusion_matrix.json')
    with open(cm_path, 'w', encoding='utf-8') as f:
        json.dump(cm_data, f, indent=2, ensure_ascii=False, default=numpy_serializer)
    
    # Guardar matriz como CSV para fácil lectura
    csv_path = os.path.join(results_dir, 'confusion_matrices', f'{experiment_name}_{timestamp}_confusion_matrix.csv')
    np.savetxt(csv_path, confusion_matrix, delimiter=',', fmt='%d', 
               header=','.join(class_names), comments='')
    
    logger.info(f"Matriz de confusión guardada:")
    logger.info(f"  JSON: {cm_path}")
    logger.info(f"  CSV: {csv_path}")
    
    # Guardar matriz de confusión como imagen usando matplotlib directamente
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix, 
               annot=True, 
               fmt='d', 
               cmap='Blues',
               xticklabels=class_names,
               yticklabels=class_names)
    
    plt.title('Matriz de Confusión')
    plt.xlabel('Predicción')
    plt.ylabel('Verdad')
    
    # Guardar imagen
    cm_plot_path = os.path.join(results_dir, 'plots', f'{experiment_name}_{timestamp}_confusion_matrix.png')
    plt.savefig(cm_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"  Imagen: {cm_plot_path}")
    
    return cm_path


def save_training_logs(trainer, results_dir, experiment_name):
    """
    Guarda los logs de entrenamiento en formato JSON.
    
    Args:
        trainer: Instancia del entrenador
        results_dir: Directorio de resultados
        experiment_name: Nombre del experimento
    """
    if not hasattr(trainer, 'train_losses'):
        logger.warning("No se encontraron logs de entrenamiento")
        return None
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    training_logs = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'training_history': {
            'train_losses': trainer.train_losses,
            'val_losses': trainer.val_losses,
            'train_accuracies': trainer.train_accuracies,
            'val_accuracies': trainer.val_accuracies,
            'epochs_trained': len(trainer.train_losses),
            'best_val_accuracy': max(trainer.val_accuracies) if trainer.val_accuracies else 0,
            'final_train_loss': trainer.train_losses[-1] if trainer.train_losses else 0,
            'final_val_loss': trainer.val_losses[-1] if trainer.val_losses else 0
        }
    }
    
    # Guardar logs de entrenamiento
    logs_path = os.path.join(results_dir, 'logs', f'{experiment_name}_{timestamp}_training_logs.json')
    with open(logs_path, 'w', encoding='utf-8') as f:
        json.dump(training_logs, f, indent=2, ensure_ascii=False, default=numpy_serializer)
    
    logger.info(f"Logs de entrenamiento guardados: {logs_path}")
    return logs_path


def create_experiment_summary(results, model_info, dataset_info, config, results_dir, experiment_name):
    """
    Crea un resumen ejecutivo del experimento.
    
    Args:
        results: Resultados de evaluación
        model_info: Información del modelo
        dataset_info: Información del dataset
        config: Configuración del experimento
        results_dir: Directorio de resultados
        experiment_name: Nombre del experimento
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    summary = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'execution_summary': {
            'dataset': {
                'total_samples': dataset_info.get('num_samples', 0),
                'occupied_samples': dataset_info.get('num_occupied', 0),
                'free_samples': dataset_info.get('num_free', 0),
                'occupation_ratio': dataset_info.get('occupation_ratio', 0)
            },
            'model': {
                'type': config.get('model_type', 'unknown'),
                'parameters': model_info.get('parameters', 0),
                'input_shape': model_info.get('input_shape', 'unknown')
            },
            'training': {
                'epochs': config.get('epochs', 0),
                'batch_size': config.get('batch_size', 0),
                'learning_rate': config.get('learning_rate', 0)
            },
            'performance': {
                'accuracy': results.get('accuracy', 0),
                'precision': results.get('precision', 0),
                'recall': results.get('recall', 0),
                'f1_score': results.get('f1_score', 0),
                'roc_auc': results.get('roc_auc', None),
                'spectrum_sensing': {
                    'probability_detection': results.get('probability_detection', None),
                    'probability_false_alarm': results.get('probability_false_alarm', None),
                    'probability_miss': results.get('probability_miss', None)
                }
            }
        }
    }
    
    # Guardar resumen
    summary_path = os.path.join(results_dir, f'{experiment_name}_{timestamp}_SUMMARY.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=numpy_serializer)
    
    logger.info(f"Resumen del experimento guardado: {summary_path}")
    return summary_path


def _spectrogram_to_iq_signal(sample):
    """
    Convierte un espectrograma a señal I/Q simulada para análisis.
    En un caso real, esto sería la señal I/Q original.
    """
    # Manejar diferentes formas de entrada
    if len(sample.shape) == 3:
        # Tensor CNN: (channels, freq_bins, time_bins) -> (freq_bins, time_bins)
        if sample.shape[0] == 1:
            sample = sample[0]  # Remover canal
        else:
            sample = sample[0]  # Tomar primer canal
    
    # Ahora sample debería ser 2D: (freq_bins, time_bins)
    freq_bins, time_bins = sample.shape
    
    # Crear señal I/Q sintética basada en la energía del espectrograma
    signal_length = time_bins * 64  # Aproximación
    iq_signal = np.zeros(signal_length, dtype=np.complex128)
    
    # Simular componentes de frecuencia basados en el espectrograma
    for f in range(freq_bins):
        for t in range(time_bins):
            if sample[f, t] > np.mean(sample):
                # Añadir componente de frecuencia
                freq = (f - freq_bins//2) / freq_bins * 0.5  # Frecuencia normalizada
                phase = 2 * np.pi * freq * np.arange(signal_length)
                amplitude = sample[f, t] / np.max(sample)
                iq_signal += amplitude * np.exp(1j * phase)
    
    return iq_signal


def main():
    """Función principal del programa."""
    
    # Configurar argumentos de línea de comandos
    parser = argparse.ArgumentParser(description='Spectrum Sensing con Deep Learning')
    parser.add_argument('--dataset', type=str, default='data/dataset_unificado.hdf5',
                       help='Ruta al dataset unificado')
    parser.add_argument('--model_type', type=str, default='standard',
                       choices=['standard', 'simple', 'multiclass'],
                       help='Tipo de modelo a usar')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Número de épocas de entrenamiento')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Tamaño del batch')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Tasa de aprendizaje')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Proporción del conjunto de prueba')
    parser.add_argument('--val_size', type=float, default=0.2,
                       help='Proporción del conjunto de validación')
    parser.add_argument('--skip_training', action='store_true',
                       help='Saltar entrenamiento y solo hacer evaluación')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Ruta al modelo pre-entrenado')
    parser.add_argument('--num_classes', type=int, default=2,
                       help='Número de clases (2 para binario)')
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='Nombre del experimento (auto-generado si no se proporciona)')
    parser.add_argument('--max_samples', type=int, default=None,
                       help='Máximo número de muestras a usar (para pruebas rápidas)')
    
    # Nuevos argumentos específicos para LTE
    parser.add_argument('--band', type=str, default='general',
                       choices=['general', 'lte'],
                       help='Banda específica a analizar')
    parser.add_argument('--channel_analysis', action='store_true',
                       help='Realizar análisis por canales individuales')
    parser.add_argument('--target_channels', type=int, nargs='+',
                       help='Canales específicos a analizar (1-5 para LTE)')
    parser.add_argument('--lte_band_only', action='store_true',
                       help='Filtrar solo señales LTE 5.9 GHz')
    parser.add_argument('--dashboard', action='store_true',
                       help='Mostrar dashboard en tiempo real')
    parser.add_argument('--dashboard_interval', type=float, default=2.0,
                       help='Intervalo de actualización del dashboard (segundos)')
    
    args = parser.parse_args()
    
    # Crear nombre del experimento si no se proporciona
    if args.experiment_name is None:
        band_suffix = f"_{args.band}" if args.band != 'general' else ""
        args.experiment_name = f"spectrum_sensing_{args.model_type}{band_suffix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Verificar directorios
    setup_directories()
    
    # Configurar logging
    results_dir = 'results'
    log_filename = setup_logging(results_dir)
    
    logger.info("="*60)
    if args.band == 'lte':
        logger.info("INICIANDO PROYECTO DE SPECTRUM SENSING - LTE 5.9 GHz")
    else:
        logger.info("INICIANDO PROYECTO DE SPECTRUM SENSING")
    logger.info("="*60)
    logger.info(f"Experimento: {args.experiment_name}")
    logger.info(f"Log file: {log_filename}")
    
    # Verificar que existe el dataset
    if not os.path.exists(args.dataset):
        logger.error(f"Dataset no encontrado: {args.dataset}")
        logger.info("Por favor, coloque el archivo dataset_unificado.hdf5 en la carpeta data/")
        return
    
    # Configuración del experimento
    experiment_config = {
        'dataset_path': args.dataset,
        'model_type': args.model_type,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'test_size': args.test_size,
        'val_size': args.val_size,
        'num_classes': args.num_classes,
        'skip_training': args.skip_training,
        'model_path': args.model_path,
        'experiment_name': args.experiment_name,
        'band': args.band,
        'channel_analysis': args.channel_analysis,
        'target_channels': args.target_channels,
        'lte_band_only': args.lte_band_only
    }
    
    try:
        # 1. CARGA DE DATOS
        logger.info("\n" + "="*50)
        logger.info("1. CARGANDO DATASET")
        logger.info("="*50)
        
        if args.band == 'lte':
            # Usar cargador específico de LTE
            from load_data import LTEDatasetLoader
            loader = LTEDatasetLoader(args.dataset, lte_band_only=args.lte_band_only)
            iq_data, labels, lte_metadata = loader.load_lte_dataset(
                max_samples=args.max_samples
            )
            
            # Información específica de LTE
            logger.info("Información del dataset LTE cargado:")
            logger.info(f"  Total de señales: {lte_metadata['total_signals_count']}")
            logger.info(f"  Señales LTE: {lte_metadata['lte_signals_count']}")
            logger.info(f"  Porcentaje LTE: {lte_metadata['lte_percentage']:.1f}%")
            
            if 'lte_statistics' in lte_metadata and lte_metadata['lte_statistics']:
                stats = lte_metadata['lte_statistics']
                logger.info(f"  Ancho de banda promedio: {stats['avg_bandwidth_mhz']:.1f} MHz")
                logger.info(f"  Uniformidad espectral promedio: {stats['avg_uniformity']:.3f}")
                logger.info(f"  Número promedio de picos: {stats['avg_peak_count']:.1f}")
            
            # Información de canales LTE
            channel_info = loader.get_lte_channel_info()
            logger.info(f"  Centro de frecuencia: {channel_info['lte_config']['center_freq']/1e9:.1f} GHz")
            logger.info(f"  Ancho de banda total: {channel_info['lte_config']['bandwidth']/1e6:.1f} MHz")
            logger.info(f"  Canales LTE: {channel_info['total_channels']}")
            logger.info(f"  Resource Blocks totales: {channel_info['total_rbs']}")
            
            dataset_info = {
                'num_samples': len(iq_data),
                'data_shape': iq_data.shape,
                'data_type': str(iq_data.dtype),
                'num_occupied': np.sum(labels),
                'num_free': len(labels) - np.sum(labels),
                'occupation_ratio': np.mean(labels),
                'is_complex': np.iscomplexobj(iq_data),
                'lte_metadata': lte_metadata,
                'channel_info': channel_info
            }
        else:
            # Usar cargador general
            loader = DatasetLoader(args.dataset)
            iq_data, labels = loader.load_dataset(max_samples=args.max_samples)
            
            # Información del dataset
            dataset_info = loader.get_dataset_info()
        
        logger.info("Información del dataset cargado:")
        for key, value in dataset_info.items():
            if key not in ['lte_metadata', 'channel_info']:
                logger.info(f"  {key}: {value}")
        
        # 2. PREPROCESAMIENTO
        logger.info("\n" + "="*50)
        logger.info("2. PREPROCESANDO DATOS")
        logger.info("="*50)
        
        if args.band == 'lte' and args.channel_analysis:
            # Usar preprocesador específico para canales LTE
            from lte_analyzer import LTEChannelAnalyzer
            lte_analyzer = LTEChannelAnalyzer(sample_rate=1e6)
            
            # Procesar con análisis de canales LTE
            logger.info("Procesando con análisis específico de canales LTE...")
            
            # Para el entrenamiento, usar preprocesador estándar
            preprocessor = SpectrumPreprocessor(nperseg=64, noverlap=32, nfft=64)
            X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.process_dataset(
                iq_data, labels, 
                test_size=args.test_size, 
                val_size=args.val_size,
                random_state=42
            )
        else:
            # Procesamiento estándar
            preprocessor = SpectrumPreprocessor(nperseg=64, noverlap=32, nfft=64)
            X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.process_dataset(
                iq_data, labels, 
                test_size=args.test_size, 
                val_size=args.val_size,
                random_state=42
            )
        
        # Crear visualizaciones de muestra en results/plots
        logger.info("Creando visualizaciones de muestra...")
        sample_spectrograms = preprocessor.iq_to_spectrogram(iq_data[:10])
        
        # Modificar create_sample_visualizations para usar results/plots
        import matplotlib.pyplot as plt
        plots_dir = os.path.join(results_dir, 'plots')
        
        # Visualizar una muestra ocupada y una libre
        occupied_idx = np.where(labels == 1)[0][0] if np.any(labels == 1) else 0
        free_idx = np.where(labels == 0)[0][0] if np.any(labels == 0) else 0
        
        preprocessor.visualize_spectrogram(
            sample_spectrograms[occupied_idx], 
            labels[occupied_idx],
            f"{plots_dir}/{args.experiment_name}_sample_occupied_spectrogram.png"
        )
        
        preprocessor.visualize_spectrogram(
            sample_spectrograms[free_idx], 
            labels[free_idx],
            f"{plots_dir}/{args.experiment_name}_sample_free_spectrogram.png"
        )
        
        # 3. CREACIÓN DEL MODELO
        logger.info("\n" + "="*50)
        logger.info("3. CREANDO MODELO")
        logger.info("="*50)
        
        # Determinar forma de entrada
        input_shape = X_train.shape[1:]  # (channels, height, width)
        logger.info(f"Forma de entrada del modelo: {input_shape}")
        
        # Crear modelo
        model = create_model(
            model_type=args.model_type,
            input_shape=input_shape,
            num_classes=args.num_classes
        )
        
        # Información del modelo
        model_info = {
            'type': args.model_type,
            'parameters': count_parameters(model),
            'input_shape': input_shape,
            'num_classes': args.num_classes,
            'architecture': str(model.__class__.__name__)
        }
        
        # Mostrar resumen del modelo
        batch_size_summary = args.batch_size
        full_input_shape = (batch_size_summary,) + input_shape
        model_summary(model, full_input_shape)
        
        # 4. ENTRENAMIENTO O CARGA DE MODELO
        trainer = None
        if not args.skip_training:
            logger.info("\n" + "="*50)
            logger.info("4. ENTRENANDO MODELO")
            logger.info("="*50)
            
            # Configuración de entrenamiento
            training_config = {
                'batch_size': args.batch_size,
                'epochs': args.epochs,
                'learning_rate': args.learning_rate,
                'weight_decay': 1e-4,
                'optimizer_type': 'adam',
                'scheduler_type': 'step',
                'scheduler_params': {'step_size': 15, 'gamma': 0.1},
                'early_stopping_patience': 10,
                'model_name': args.experiment_name
            }
            
            # Entrenar modelo
            trainer = train_spectrum_sensing_model(
                X_train, y_train, X_val, y_val,
                model, training_config
            )
            
            # Guardar logs de entrenamiento
            save_training_logs(trainer, results_dir, args.experiment_name)
            
            logger.info("Entrenamiento completado!")
            
        else:
            logger.info("\n" + "="*50)
            logger.info("4. CARGANDO MODELO PRE-ENTRENADO")
            logger.info("="*50)
            
            if args.model_path and os.path.exists(args.model_path):
                from train import SpectrumSensingTrainer
                trainer = SpectrumSensingTrainer(model)
                trainer.load_model(args.model_path)
                logger.info(f"Modelo cargado desde: {args.model_path}")
            else:
                logger.warning("No se especificó modelo o no existe. Usando modelo con pesos aleatorios.")
        
        # 5. EVALUACIÓN COMPREHENSIVA
        logger.info("\n" + "="*50)
        logger.info("5. EVALUANDO MODELO")
        logger.info("="*50)
        
        # Crear evaluador personalizado para guardar en results/
        class CustomSpectrumSensingEvaluator(SpectrumSensingEvaluator):
            def __init__(self, model, device=None):
                super().__init__(model, device, plot_save_dir=os.path.join(results_dir, 'plots'))
        
        evaluator = CustomSpectrumSensingEvaluator(model)
        
        # Evaluación comprehensiva
        evaluation_results = evaluator.comprehensive_evaluation(
            X_test, y_test,
            model_name=args.experiment_name,
            class_names=['Libre', 'Ocupado'] if args.num_classes == 2 else None
        )
        
        # Análisis específico de spectrum sensing
        if args.num_classes == 2:
            sensing_results = evaluator.spectrum_sensing_analysis(
                X_test, y_test,
                model_name=args.experiment_name
            )
            
            # Combinar resultados
            evaluation_results.update(sensing_results)
            
            logger.info("\nMétricas específicas de Spectrum Sensing:")
            logger.info(f"  Probabilidad de Detección: {sensing_results['probability_detection']:.4f}")
            logger.info(f"  Probabilidad de Falsa Alarma: {sensing_results['probability_false_alarm']:.4f}")
            logger.info(f"  Probabilidad de Falla: {sensing_results['probability_miss']:.4f}")
        
        # 6. ANÁLISIS ESPECÍFICO DE CANALES LTE
        logger.info("\n" + "="*50)
        logger.info("6. ANÁLISIS ESPECÍFICO DE CANALES LTE")
        logger.info("="*50)
        
        # Crear analizador LTE
        from src.lte_analyzer import LTEChannelAnalyzer
        lte_analyzer = LTEChannelAnalyzer(sample_rate=1e6)
        
        # Analizar múltiples muestras para obtener estadísticas reales
        logger.info("Analizando múltiples muestras para estadísticas por canal LTE...")
        
        # Usar muestras de prueba para el análisis
        test_samples = X_test[:min(50, len(X_test))]  # Analizar hasta 50 muestras
        
        # Estadísticas por canal LTE
        lte_channel_stats = {i: {'occupied': 0, 'free': 0, 'total': 0, 'confidences': [], 'energies': []} 
                            for i in range(1, 6)}  # 5 canales LTE
        
        # Analizar cada muestra
        for i, sample in enumerate(test_samples):
            if i % 10 == 0:
                logger.info(f"Procesando muestra LTE {i+1}/{len(test_samples)}...")
            
            # Convertir espectrograma a señal I/Q simulada para análisis
            iq_signal = _spectrogram_to_iq_signal(sample)
            
            # Analizar canales LTE
            channel_results = lte_analyzer.analyze_lte_channels(iq_signal)
            
            # Acumular estadísticas
            for channel_id, result in channel_results.items():
                if result['status'] != 'NO_DATA':
                    lte_channel_stats[channel_id]['total'] += 1
                    lte_channel_stats[channel_id]['confidences'].append(result['confidence'])
                    lte_channel_stats[channel_id]['energies'].append(result['energy_level'])
                    
                    if result['status'] == 'OCUPADO':
                        lte_channel_stats[channel_id]['occupied'] += 1
                    else:
                        lte_channel_stats[channel_id]['free'] += 1
        
        # Calcular resultados finales por canal LTE
        lte_final_results = {}
        
        for channel_id in range(1, 6):
            stats = lte_channel_stats[channel_id]
            if stats['total'] > 0:
                occupation_rate = stats['occupied'] / stats['total']
                avg_confidence = np.mean(stats['confidences'])
                avg_energy = np.mean(stats['energies'])
                
                lte_final_results[channel_id] = {
                    'channel_id': channel_id,
                    'name': f'Canal LTE {channel_id}',
                    'is_occupied': occupation_rate > 0.5,
                    'confidence': avg_confidence,
                    'occupation_rate': occupation_rate,
                    'avg_energy': avg_energy,
                    'samples_analyzed': stats['total'],
                    'occupied_samples': stats['occupied'],
                    'free_samples': stats['free'],
                    'status': 'OCUPADO' if occupation_rate > 0.5 else 'LIBRE'
                }
            else:
                lte_final_results[channel_id] = {
                    'channel_id': channel_id,
                    'name': f'Canal LTE {channel_id}',
                    'is_occupied': False,
                    'confidence': 0.0,
                    'occupation_rate': 0.0,
                    'avg_energy': 0.0,
                    'samples_analyzed': 0,
                    'occupied_samples': 0,
                    'free_samples': 0,
                    'status': 'NO_DATA'
                }
        
        # Generar reporte LTE
        lte_report = lte_analyzer.generate_lte_channel_report(lte_final_results)
        print("\n" + lte_report)
        
        # Guardar análisis LTE
        lte_analysis_path = lte_analyzer.save_lte_channel_analysis(
            lte_final_results, 
            args.experiment_name,
            'results/lte_channel_analysis'
        )
        
        # Crear visualización LTE
        lte_plot_path = f'results/plots/{args.experiment_name}_lte_channels.png'
        lte_analyzer.visualize_lte_channel_status(lte_final_results, lte_plot_path)
        
        logger.info(f"Análisis LTE guardado: {lte_analysis_path}")
        logger.info(f"Visualización LTE guardada: {lte_plot_path}")
        
        # 7. GUARDAR TODOS LOS RESULTADOS
        logger.info("\n" + "="*50)
        logger.info("7. GUARDANDO RESULTADOS COMPLETOS")
        logger.info("="*50)
        
        # Guardar matriz de confusión
        confusion_matrix = np.array(evaluation_results['confusion_matrix'])
        class_names = ['Libre', 'Ocupado'] if args.num_classes == 2 else [f'Clase {i}' for i in range(args.num_classes)]
        save_confusion_matrix_data(confusion_matrix, class_names, results_dir, args.experiment_name)
        
        # Guardar resultados completos
        save_complete_results(
            evaluation_results, model_info, dataset_info, 
            experiment_config, results_dir, args.experiment_name
        )
        
        # Crear resumen ejecutivo
        create_experiment_summary(
            evaluation_results, model_info, dataset_info,
            experiment_config, results_dir, args.experiment_name
        )
        
        # 8. RESUMEN FINAL
        logger.info("\n" + "="*60)
        logger.info("8. RESUMEN FINAL")
        logger.info("="*60)
        logger.info(f"Experimento: {args.experiment_name}")
        logger.info(f"Modelo: {args.model_type}")
        logger.info(f"Parámetros del modelo: {model_info['parameters']:,}")
        logger.info(f"Conjunto de entrenamiento: {len(X_train)} muestras")
        logger.info(f"Conjunto de validación: {len(X_val)} muestras")
        logger.info(f"Conjunto de prueba: {len(X_test)} muestras")
        logger.info(f"Accuracy final: {evaluation_results['accuracy']:.4f}")
        logger.info(f"Precision: {evaluation_results['precision']:.4f}")
        logger.info(f"Recall: {evaluation_results['recall']:.4f}")
        logger.info(f"F1-Score: {evaluation_results['f1_score']:.4f}")
        logger.info(f"ROC AUC: {evaluation_results['roc_auc']:.4f}")
        logger.info(f"PR AUC: {evaluation_results['pr_auc']:.4f}")
        
        if args.num_classes == 2:
            logger.info(f"Probabilidad de Detección (Pd): {evaluation_results['probability_detection']:.4f}")
            logger.info(f"Probabilidad de Falsa Alarma (Pfa): {evaluation_results['probability_false_alarm']:.4f}")
            logger.info(f"Probabilidad de Falla (Pm): {evaluation_results['probability_miss']:.4f}")
        
        logger.info("\nArchivos generados en results/:")
        logger.info(f"  📁 results/logs/ - Logs detallados del experimento")
        logger.info(f"  📁 results/metrics/ - Métricas completas en JSON/pickle")
        logger.info(f"  📁 results/confusion_matrices/ - Matrices de confusión")
        logger.info(f"  📁 results/models/ - Mejores modelos entrenados")
        logger.info(f"  📁 results/plots/ - Visualizaciones y gráficos")
        logger.info(f"  📄 results/{args.experiment_name}_*_SUMMARY.json - Resumen ejecutivo")
        
        logger.info("\nArchivos adicionales en outputs/:")
        logger.info("  📁 outputs/models/ - Todos los checkpoints del modelo")
        logger.info("  📁 outputs/plots/ - Gráficos de entrenamiento")
        
        logger.info(f"\n🎉 ¡Proyecto de Spectrum Sensing completado exitosamente!")
        logger.info(f"📊 Experimento: {args.experiment_name}")
        logger.info(f"🎯 Accuracy: {evaluation_results['accuracy']:.4f}")
        
        return evaluation_results
        
    except Exception as e:
        logger.error(f"Error durante la ejecución: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise


def demo_mode():
    """
    Modo demostración con datos sintéticos para probar el pipeline.
    """
    # Verificar directorios
    setup_directories()
    
    # Configurar logging para demo
    results_dir = 'results'
    log_filename = setup_logging(results_dir)
    
    logger.info("="*60)
    logger.info("MODO DEMOSTRACIÓN - DATOS SINTÉTICOS")
    logger.info("="*60)
    logger.info(f"Log file: {log_filename}")
    
    experiment_name = f"demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Generar datos sintéticos
    logger.info("Generando datos sintéticos...")
    
    n_samples = 1000
    signal_length = 256
    iq_data = []
    labels = []
    
    np.random.seed(42)  # Para reproducibilidad
    
    for i in range(n_samples):
        if i < n_samples // 2:
            # Señal ocupada: múltiples componentes espectrales + ruido
            t = np.linspace(0, 1, signal_length)
            
            # Componente principal
            freq1 = 10 + 5 * np.random.randn()
            signal1 = np.exp(1j * 2 * np.pi * freq1 * t)
            
            # Componente secundaria
            freq2 = 25 + 3 * np.random.randn()
            signal2 = 0.5 * np.exp(1j * 2 * np.pi * freq2 * t)
            
            # Ruido
            noise = 0.2 * (np.random.randn(signal_length) + 1j * np.random.randn(signal_length))
            
            iq_sample = signal1 + signal2 + noise
            labels.append(1)  # Ocupado
        else:
            # Señal libre: solo ruido
            noise = 0.3 * (np.random.randn(signal_length) + 1j * np.random.randn(signal_length))
            iq_sample = noise
            labels.append(0)  # Libre
        
        iq_data.append(iq_sample)
    
    iq_data = np.array(iq_data)
    labels = np.array(labels)
    
    logger.info(f"Datos sintéticos generados: {iq_data.shape}")
    logger.info(f"Distribución de clases: {np.bincount(labels)}")
    
    # Configuración del experimento demo
    demo_config = {
        'dataset_type': 'synthetic',
        'model_type': 'simple',
        'epochs': 10,
        'batch_size': 16,
        'learning_rate': 0.01,
        'experiment_name': experiment_name,
        'n_samples': n_samples,
        'signal_length': signal_length
    }
    
    # Continuar con el pipeline normal
    try:
        # Preprocesamiento
        logger.info("Preprocesando datos sintéticos...")
        preprocessor = SpectrumPreprocessor(nperseg=32, noverlap=16, nfft=32)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.process_dataset(
            iq_data, labels, test_size=0.2, val_size=0.2, random_state=42
        )
        
        # Modelo
        logger.info("Creando modelo para demostración...")
        input_shape = X_train.shape[1:]
        model = create_model('simple', input_shape, num_classes=2)
        
        # Información del modelo
        model_info = {
            'type': 'simple',
            'parameters': count_parameters(model),
            'input_shape': input_shape,
            'num_classes': 2,
            'architecture': str(model.__class__.__name__)
        }
        
        # Entrenamiento rápido
        logger.info("Entrenamiento rápido de demostración...")
        training_config = {
            'batch_size': 16,
            'epochs': 10,  # Pocas épocas para demo
            'learning_rate': 0.01,
            'model_name': experiment_name
        }
        
        trainer = train_spectrum_sensing_model(
            X_train, y_train, X_val, y_val, model, training_config
        )
        
        # Guardar logs de entrenamiento demo
        save_training_logs(trainer, results_dir, experiment_name)
        
        # Evaluación
        logger.info("Evaluando modelo de demostración...")
        
        # Crear evaluador personalizado para demo
        class CustomSpectrumSensingEvaluator(SpectrumSensingEvaluator):
            def __init__(self, model, device=None):
                super().__init__(model, device, plot_save_dir=os.path.join(results_dir, 'plots'))
        
        evaluator = CustomSpectrumSensingEvaluator(model)
        evaluation_results = evaluator.comprehensive_evaluation(
            X_test, y_test, 
            model_name=experiment_name,
            class_names=['Libre', 'Ocupado']
        )
        
        # Análisis específico de spectrum sensing para demo
        sensing_results = evaluator.spectrum_sensing_analysis(X_test, y_test, experiment_name)
        evaluation_results.update(sensing_results)
        
        # Dataset info sintético
        dataset_info = {
            'num_samples': n_samples,
            'num_occupied': np.sum(labels),
            'num_free': len(labels) - np.sum(labels),
            'occupation_ratio': np.mean(labels),
            'is_complex': True,
            'data_type': 'synthetic',
            'signal_length': signal_length
        }
        
        # Guardar todos los resultados del demo
        logger.info("Guardando resultados de la demostración...")
        
        # Guardar matriz de confusión
        confusion_matrix = np.array(evaluation_results['confusion_matrix'])
        save_confusion_matrix_data(confusion_matrix, ['Libre', 'Ocupado'], results_dir, experiment_name)
        
        # Guardar resultados completos
        save_complete_results(
            evaluation_results, model_info, dataset_info, 
            demo_config, results_dir, experiment_name
        )
        
        # Crear resumen ejecutivo
        create_experiment_summary(
            evaluation_results, model_info, dataset_info,
            demo_config, results_dir, experiment_name
        )
        
        logger.info(f"\nResultados de la demostración:")
        logger.info(f"  Accuracy: {evaluation_results['accuracy']:.4f}")
        logger.info(f"  Precision: {evaluation_results['precision']:.4f}")
        logger.info(f"  Recall: {evaluation_results['recall']:.4f}")
        logger.info(f"  F1-Score: {evaluation_results['f1_score']:.4f}")
        logger.info(f"  ROC AUC: {evaluation_results['roc_auc']:.4f}")
        logger.info(f"  Probabilidad de Detección: {evaluation_results['probability_detection']:.4f}")
        logger.info(f"  Probabilidad de Falsa Alarma: {evaluation_results['probability_false_alarm']:.4f}")
        
        logger.info("\nArchivos generados en results/:")
        logger.info(f"  📁 results/logs/ - Logs del experimento demo")
        logger.info(f"  📁 results/metrics/ - Métricas completas en JSON/pickle")
        logger.info(f"  📁 results/confusion_matrices/ - Matriz de confusión")
        logger.info(f"  📁 results/plots/ - Visualizaciones")
        logger.info(f"  📄 results/{experiment_name}_*_SUMMARY.json - Resumen ejecutivo")
        
        logger.info(f"\n🎉 ¡Demostración completada exitosamente!")
        logger.info(f"📊 Experimento: {experiment_name}")
        logger.info(f"🎯 Accuracy: {evaluation_results['accuracy']:.4f}")
        
        return evaluation_results
        
    except Exception as e:
        logger.error(f"❌ Error en modo demostración: {str(e)}")
        
        # Guardar información del error
        error_info = {
            'experiment_name': experiment_name,
            'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S"),
            'error': str(e),
            'config': demo_config,
            'mode': 'demo'
        }
        
        error_path = os.path.join(results_dir, 'logs', f'{experiment_name}_DEMO_ERROR.json')
        with open(error_path, 'w') as f:
            json.dump(error_info, f, indent=2, default=str)
        
        raise


if __name__ == "__main__":
    try:
        # Verificar si se debe ejecutar en modo demo
        if len(sys.argv) > 1 and sys.argv[1] == 'demo':
            demo_mode()
        else:
            main()
    except KeyboardInterrupt:
        logger.info("\n⏹️  Ejecución interrumpida por el usuario")
    except Exception as e:
        logger.error(f"💥 Error fatal: {str(e)}")
        sys.exit(1)