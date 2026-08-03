import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

def entrenar_modelo():
    print("Cargando el conjunto de datos MNIST...")
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()


    x_train = x_train / 255.0
    x_test = x_test / 255.0

    print("Construyendo la red neuronal...")
    model = Sequential([
        # Capa de entrada
        Flatten(input_shape=(28, 28), name="Capa_Entrada"),
        
        # Dos capas ocultas
        Dense(128, activation='relu', name="Capa_Oculta_1"),
        Dense(64, activation='relu', name="Capa_Oculta_2"),
        
        # Capa de salida con 10 neuronas
        Dense(10, activation='softmax', name="Capa_Salida")
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("Entrenando el modelo...")
    model.fit(x_train, y_train, epochs=5)

    print("\nEvaluando el modelo con el conjunto de prueba de MNIST:")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"Precisión en el conjunto de prueba: {test_acc*100:.2f}%\n")
    
    return model

def preprocesar_imagen(ruta_imagen):
    # Leer imagen en escala de grises
    img = cv2.imread(ruta_imagen, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Redimensionar a 28x28 píxeles
    img_resized = cv2.resize(img, (28, 28))

    # Inversión de colores
    img_inverted = cv2.bitwise_not(img_resized)

    # 4. Normalización
    img_normalized = img_inverted / 255.0

    return img_normalized

def evaluar_imagenes_propias(modelo, directorio_base):
    if not os.path.exists(directorio_base):
        print(f"No se encontró el directorio '{directorio_base}'. Asegúrate de crearlo y organizar tus imágenes.")
        return

    print("Procesando y evaluando imágenes propias...")
    
    # Recorrer las carpetas del 0 al 9
    for etiqueta_real in range(10):
        ruta_carpeta = os.path.join(directorio_base, str(etiqueta_real))
        
        if not os.path.exists(ruta_carpeta):
            continue
            
        for nombre_archivo in os.listdir(ruta_carpeta):
            ruta_imagen = os.path.join(ruta_carpeta, nombre_archivo)
            
            # Solo procesar archivos de imagen
            if ruta_imagen.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_procesada = preprocesar_imagen(ruta_imagen)
                
                if img_procesada is not None:
                    # Preparar la imagen para el modelo
                    img_batch = np.expand_dims(img_procesada, axis=0)
                    
                    # Realizar la predicción
                    predicciones = modelo.predict(img_batch, verbose=0)
                    etiqueta_predicha = np.argmax(predicciones)
                    probabilidad = np.max(predicciones) * 100
                    
                    # Mostrar resultados en consola
                    print(f"Archivo: {nombre_archivo} | Real: {etiqueta_real} | Predicción: {etiqueta_predicha} | Prob: {probabilidad:.2f}%")
                    
                    # Visualizar la imagen y los resultados
                    plt.figure(figsize=(3, 3))
                    plt.imshow(img_procesada, cmap='gray')
                    plt.title(f"Real: {etiqueta_real} | Pred: {etiqueta_predicha}\nProb: {probabilidad:.2f}%", fontsize=10)
                    plt.axis('off')
                    plt.show()

if __name__ == "__main__":
    modelo_entrenado = entrenar_modelo()
    carpeta_imagenes = "digitos"
    evaluar_imagenes_propias(modelo_entrenado, carpeta_imagenes)