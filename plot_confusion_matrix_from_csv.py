import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_confusion_matrix_from_csv(csv_path, output_path, class_names=None, title="Matriz de Confusión"):
    df = pd.read_csv(csv_path)
    # Si la matriz es cuadrada y no tiene índice, usar columnas para ambos ejes
    if df.shape[0] == df.shape[1] and (df.columns[0].lower() != df.index.name):
        xticklabels = list(df.columns)
        yticklabels = list(df.columns)
        cm = df.values
    else:
        # Si hay una columna de índice, usarla
        df = pd.read_csv(csv_path, index_col=0)
        xticklabels = list(df.columns)
        yticklabels = list(df.index)
        cm = df.values
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=xticklabels, yticklabels=yticklabels)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"✅ Imagen guardada en: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convierte un CSV de matriz de confusión en una imagen PNG.")
    parser.add_argument('--csv', type=str, required=True, help='Ruta al archivo CSV de la matriz de confusión')
    parser.add_argument('--output', type=str, required=True, help='Ruta de salida para la imagen PNG')
    parser.add_argument('--class_names', type=str, nargs='*', default=None, help='Nombres de las clases (opcional)')
    parser.add_argument('--title', type=str, default='Matriz de Confusión', help='Título de la imagen')
    args = parser.parse_args()

    plot_confusion_matrix_from_csv(args.csv, args.output, args.class_names, args.title)

if __name__ == "__main__":
    main() 