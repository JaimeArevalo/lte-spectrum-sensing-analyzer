"""
Módulo de evaluación para modelos de spectrum sensing.
Autor: Proyecto Spectrum Sensing
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report, roc_curve, 
    auc, precision_recall_curve
)
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import os
from typing import Dict, List, Tuple, Optional
import logging
import json

logger = logging.getLogger(__name__)


class SpectrumSensingEvaluator:
    """
    Clase para evaluar modelos de spectrum sensing.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 device: str = None,
                 plot_save_dir: str = "../outputs/plots/"):
        """
        Inicializa el evaluador.
        
        Args:
            model (nn.Module): Modelo a evaluar
            device (str): Dispositivo de cómputo
            plot_save_dir (str): Directorio para guardar gráficos
        """
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.plot_save_dir = plot_save_dir
        
        os.makedirs(plot_save_dir, exist_ok=True)
        
        logger.info(f"Evaluador inicializado en dispositivo: {self.device}")
    
    def predict(self, X: np.ndarray, batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """
        Realiza predicciones sobre un conjunto de datos.
        
        Args:
            X (np.ndarray): Datos de entrada
            batch_size (int): Tamaño del batch
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Predicciones y probabilidades
        """
        self.model.eval()
        
        # Crear DataLoader
        X_tensor = torch.FloatTensor(X)
        dataset = TensorDataset(X_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        predictions = []
        probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicciones"):
                data = batch[0].to(self.device)
                
                outputs = self.model(data)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
        
        return np.array(predictions), np.array(probabilities)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray, 
                batch_size: int = 32) -> Dict:
        """
        Evalúa el modelo en un conjunto de prueba.
        
        Args:
            X_test (np.ndarray): Datos de prueba
            y_test (np.ndarray): Etiquetas verdaderas
            batch_size (int): Tamaño del batch
            
        Returns:
            Dict: Métricas de evaluación
        """
        logger.info("Iniciando evaluación del modelo...")
        
        # Realizar predicciones
        y_pred, y_probs = self.predict(X_test, batch_size)
        
        # Calcular métricas básicas
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average='weighted'
        )
        
        # Métricas por clase
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            y_test, y_pred, average=None
        )
        
        # Matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        
        # Métricas para clasificación binaria
        if len(np.unique(y_test)) == 2:
            # ROC AUC
            fpr, tpr, _ = roc_curve(y_test, y_probs[:, 1])
            roc_auc = auc(fpr, tpr)
            
            # Precision-Recall AUC
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_probs[:, 1])
            pr_auc = auc(recall_curve, precision_curve)
            
            # Sensibilidad y especificidad
            tn, fp, fn, tp = cm.ravel()
            sensitivity = tp / (tp + fn)  # Recall para clase positiva
            specificity = tn / (tn + fp)  # Recall para clase negativa
            
        else:
            roc_auc = None
            pr_auc = None
            sensitivity = None
            specificity = None
        
        # Compilar resultados
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class.tolist(),
            'recall_per_class': recall_per_class.tolist(),
            'f1_per_class': f1_per_class.tolist(),
            'confusion_matrix': cm.tolist(),
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'support': support.tolist() if hasattr(support, 'tolist') else support,
            'num_samples': len(y_test),
            'num_classes': len(np.unique(y_test))
        }
        
        # Logging de resultados
        logger.info("Métricas de evaluación:")
        logger.info(f"  Accuracy: {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        logger.info(f"  F1-Score: {f1:.4f}")
        
        if roc_auc is not None:
            logger.info(f"  ROC AUC: {roc_auc:.4f}")
            logger.info(f"  PR AUC: {pr_auc:.4f}")
            logger.info(f"  Sensibilidad: {sensitivity:.4f}")
            logger.info(f"  Especificidad: {specificity:.4f}")
        
        return results
    
    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, 
                             class_names: List[str] = None,
                             title: str = "Matriz de Confusión",
                             save_path: str = None) -> None:
        """
        Grafica la matriz de confusión.
        
        Args:
            confusion_matrix (np.ndarray): Matriz de confusión
            class_names (List[str]): Nombres de las clases
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
        """
        plt.figure(figsize=(10, 8))
        
        if class_names is None:
            class_names = [f'Clase {i}' for i in range(len(confusion_matrix))]
        
        # Normalizar para mostrar porcentajes
        cm_normalized = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        
        # Crear heatmap
        sns.heatmap(cm_normalized, 
                   annot=True, 
                   fmt='.2%', 
                   cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names,
                   cbar_kws={'label': 'Porcentaje'})
        
        plt.title(title)
        plt.xlabel('Predicción')
        plt.ylabel('Verdad')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Matriz de confusión guardada: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_probs: np.ndarray,
                      title: str = "Curva ROC",
                      save_path: str = None) -> None:
        """
        Grafica la curva ROC para clasificación binaria.
        
        Args:
            y_true (np.ndarray): Etiquetas verdaderas
            y_probs (np.ndarray): Probabilidades de la clase positiva
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
        """
        if len(np.unique(y_true)) != 2:
            logger.warning("Curva ROC solo disponible para clasificación binaria")
            return
        
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Tasa de Falsos Positivos')
        plt.ylabel('Tasa de Verdaderos Positivos')
        plt.title(title)
        plt.legend(loc="lower right")
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Curva ROC guardada: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_probs: np.ndarray,
                                   title: str = "Curva Precision-Recall",
                                   save_path: str = None) -> None:
        """
        Grafica la curva Precision-Recall para clasificación binaria.
        
        Args:
            y_true (np.ndarray): Etiquetas verdaderas
            y_probs (np.ndarray): Probabilidades de la clase positiva
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
        """
        if len(np.unique(y_true)) != 2:
            logger.warning("Curva PR solo disponible para clasificación binaria")
            return
        
        precision, recall, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'PR curve (AUC = {pr_auc:.2f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(title)
        plt.legend(loc="lower left")
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Curva PR guardada: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 class_names: List[str] = None,
                                 title: str = "Reporte de Clasificación",
                                 save_path: str = None) -> None:
        """
        Crea un gráfico visual del reporte de clasificación.
        
        Args:
            y_true (np.ndarray): Etiquetas verdaderas
            y_pred (np.ndarray): Predicciones
            class_names (List[str]): Nombres de las clases
            title (str): Título del gráfico
            save_path (str): Ruta para guardar el gráfico
        """
        from sklearn.metrics import classification_report
        
        if class_names is None:
            class_names = [f'Clase {i}' for i in range(len(np.unique(y_true)))]
        
        # Obtener reporte como diccionario
        report = classification_report(y_true, y_pred, 
                                     target_names=class_names, 
                                     output_dict=True)
        
        # Extraer métricas por clase
        metrics_data = []
        for class_name in class_names:
            if class_name in report:
                metrics_data.append([
                    report[class_name]['precision'],
                    report[class_name]['recall'],
                    report[class_name]['f1-score']
                ])
        
        metrics_data = np.array(metrics_data)
        
        # Crear heatmap
        plt.figure(figsize=(10, 6))
        sns.heatmap(metrics_data.T, 
                   annot=True, 
                   fmt='.3f', 
                   cmap='RdYlBu_r',
                   xticklabels=class_names,
                   yticklabels=['Precision', 'Recall', 'F1-Score'],
                   cbar_kws={'label': 'Score'})
        
        plt.title(title)
        plt.xlabel('Clases')
        plt.ylabel('Métricas')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Reporte de clasificación guardado: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def comprehensive_evaluation(self, X_test: np.ndarray, y_test: np.ndarray,
                               model_name: str = "spectrum_sensing_model",
                               class_names: List[str] = None,
                               batch_size: int = 32) -> Dict:
        """
        Realiza una evaluación comprehensiva del modelo.
        
        Args:
            X_test (np.ndarray): Datos de prueba
            y_test (np.ndarray): Etiquetas verdaderas
            model_name (str): Nombre del modelo para archivos
            class_names (List[str]): Nombres de las clases
            batch_size (int): Tamaño del batch
            
        Returns:
            Dict: Resultados completos de la evaluación
        """
        logger.info("Iniciando evaluación comprehensiva...")
        
        # Evaluación básica
        results = self.evaluate(X_test, y_test, batch_size)
        
        # Predicciones para gráficos
        y_pred, y_probs = self.predict(X_test, batch_size)
        
        # Configurar nombres de clases por defecto
        if class_names is None:
            if results['num_classes'] == 2:
                class_names = ['Libre', 'Ocupado']
            else:
                class_names = [f'Clase {i}' for i in range(results['num_classes'])]
        
        # Generar gráficos
        base_path = os.path.join(self.plot_save_dir, model_name)
        
        # Matriz de confusión
        self.plot_confusion_matrix(
            np.array(results['confusion_matrix']),
            class_names,
            save_path=f"{base_path}_confusion_matrix.png"
        )
        
        # Reporte de clasificación
        self.plot_classification_report(
            y_test, y_pred, class_names,
            save_path=f"{base_path}_classification_report.png"
        )
        
        # Curvas para clasificación binaria
        if results['num_classes'] == 2:
            self.plot_roc_curve(
                y_test, y_probs[:, 1],
                save_path=f"{base_path}_roc_curve.png"
            )
            
            self.plot_precision_recall_curve(
                y_test, y_probs[:, 1],
                save_path=f"{base_path}_pr_curve.png"
            )
        
        # Guardar resultados en JSON
        results_path = os.path.join(self.plot_save_dir, f"{model_name}_evaluation_results.json")
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Evaluación comprehensiva completada. Resultados guardados en {self.plot_save_dir}")
        
        return results
    
    def spectrum_sensing_analysis(self, X_test: np.ndarray, y_test: np.ndarray,
                                 model_name: str = "spectrum_sensing_model") -> Dict:
        """
        Análisis específico para spectrum sensing con métricas de comunicaciones.
        
        Args:
            X_test (np.ndarray): Datos de prueba
            y_test (np.ndarray): Etiquetas verdaderas (0: libre, 1: ocupado)
            model_name (str): Nombre del modelo
            
        Returns:
            Dict: Métricas específicas de spectrum sensing
        """
        logger.info("Realizando análisis específico de spectrum sensing...")
        
        # Evaluación básica
        results = self.evaluate(X_test, y_test)
        
        if results['num_classes'] == 2:
            # Métricas específicas de spectrum sensing
            cm = np.array(results['confusion_matrix'])
            tn, fp, fn, tp = cm.ravel()
            
            # Probabilidad de detección (Pd) = Sensibilidad
            probability_detection = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            # Probabilidad de falsa alarma (Pfa)
            probability_false_alarm = fp / (fp + tn) if (fp + tn) > 0 else 0
            
            # Probabilidad de falla de detección (Pm)
            probability_miss = fn / (fn + tp) if (fn + tp) > 0 else 0
            
            # Métricas de comunicaciones
            sensing_results = {
                'probability_detection': probability_detection,
                'probability_false_alarm': probability_false_alarm,
                'probability_miss': probability_miss,
                'sensitivity': results['sensitivity'],
                'specificity': results['specificity'],
                'true_negatives': int(tn),
                'false_positives': int(fp),
                'false_negatives': int(fn),
                'true_positives': int(tp)
            }
            
            results.update(sensing_results)
            
            logger.info("Métricas de Spectrum Sensing:")
            logger.info(f"  Probabilidad de Detección (Pd): {probability_detection:.4f}")
            logger.info(f"  Probabilidad de Falsa Alarma (Pfa): {probability_false_alarm:.4f}")
            logger.info(f"  Probabilidad de Falla (Pm): {probability_miss:.4f}")
        
        return results


def evaluate_spectrum_sensing_model(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray,
                                   model_name: str = "spectrum_sensing_model",
                                   device: str = None) -> Dict:
    """
    Función de conveniencia para evaluar un modelo de spectrum sensing.
    
    Args:
        model (nn.Module): Modelo entrenado
        X_test (np.ndarray): Datos de prueba
        y_test (np.ndarray): Etiquetas verdaderas
        model_name (str): Nombre del modelo
        device (str): Dispositivo de cómputo
        
    Returns:
        Dict: Resultados de la evaluación
    """
    evaluator = SpectrumSensingEvaluator(model, device)
    return evaluator.comprehensive_evaluation(X_test, y_test, model_name)


if __name__ == "__main__":
    # Ejemplo de uso con datos sintéticos
    from model import create_model
    
    logger.info("Ejecutando ejemplo de evaluación...")
    
    # Crear datos sintéticos
    batch_size = 16
    channels = 1
    height = 64
    width = 64
    num_samples = 100
    
    X_test = np.random.randn(num_samples, channels, height, width).astype(np.float32)
    y_test = np.random.randint(0, 2, num_samples)
    
    # Crear y "entrenar" modelo (pesos aleatorios para el ejemplo)
    model = create_model("simple", (channels, height, width), num_classes=2)
    
    # Evaluar
    results = evaluate_spectrum_sensing_model(model, X_test, y_test, "test_evaluation")
    
    print("Ejemplo de evaluación completado exitosamente!")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"F1-Score: {results['f1_score']:.4f}")