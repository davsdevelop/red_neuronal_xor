import math
import random
import time

# ==========================================
# ARTE ASCII - INTERFAZ DE CONSOLA
# ==========================================
def mostrar_cabecera():
    arte = """
    ========================================================
             [ RED NEURONAL DESDE CERO - MLP ]
    ========================================================
          Entradas         Capa Oculta         Salida
    
           ( x1 ) ----------- ( h1 ) 
                 \\           /      \\
                  \\         /        \\
                   \\       /          \\
                    \\     /            ( y )  Predicción
                     \\   /            /
                      \\ /            /
                       X            /
                      / \\          /
                     /   \\        /
                    /     \\      /
                   /       \\    /
           ( x2 ) ----------- ( h2 )
           
    Red Neuronal configurada para resolver la compuerta XOR.
    Sin librerías externas. Matemáticas y lógica pura.
    ========================================================
    """
    print(arte)

# ==========================================
# NÚCLEO DE LA RED NEURONAL
# ==========================================
class RedNeuronalSimple:
    def __init__(self):
        # Fijamos la semilla para asegurar convergencia en la demostración
        random.seed(42)
        
        self.tasa_aprendizaje = 0.5
        
        # Pesos (W) y Sesgos (Bias) inicializados aleatoriamente entre -1 y 1
        # W de Entrada -> Capa Oculta (Matriz 2x2: 2 entradas, 2 neuronas ocultas)
        self.w_ih = [[random.uniform(-1, 1) for _ in range(2)] for _ in range(2)]
        self.b_h = [random.uniform(-1, 1) for _ in range(2)]
        
        # W de Capa Oculta -> Salida (Vector 2x1: 2 neuronas ocultas, 1 salida)
        self.w_ho = [random.uniform(-1, 1) for _ in range(2)]
        self.b_o = random.uniform(-1, 1)

    def funcion_activacion(self, x):
        # Función Sigmoide: comprime el valor entre 0 y 1
        return 1.0 / (1.0 + math.exp(-x))

    def derivada_activacion(self, x):
        # Derivada de la Sigmoide (asume que 'x' ya pasó por la sigmoide)
        return x * (1.0 - x)

    def entrenar(self, entrada, salida_esperada):
        # --------------------------------------------------
        # 1. FORWARD PROPAGATION (Propagación hacia adelante)
        # --------------------------------------------------
        # Calcular valores de la capa oculta
        oculta = [0.0, 0.0]
        for i in range(2):
            suma = self.b_h[i]
            for j in range(2):
                suma += entrada[j] * self.w_ih[j][i]
            oculta[i] = self.funcion_activacion(suma)
        
        # Calcular valor de la capa de salida
        suma_salida = self.b_o
        for i in range(2):
            suma_salida += oculta[i] * self.w_ho[i]
        salida_obtenida = self.funcion_activacion(suma_salida)
        
        # --------------------------------------------------
        # 2. BACKPROPAGATION (Propagación del error hacia atrás)
        # --------------------------------------------------
        # Calcular error y gradiente en la capa de salida
        error_salida = salida_esperada - salida_obtenida
        gradiente_salida = error_salida * self.derivada_activacion(salida_obtenida)
        
        # Calcular error y gradiente en la capa oculta
        gradientes_oculta = [0.0, 0.0]
        for i in range(2):
            error_oculta = gradiente_salida * self.w_ho[i]
            gradientes_oculta[i] = error_oculta * self.derivada_activacion(oculta[i])
        
        # --------------------------------------------------
        # 3. ACTUALIZACIÓN DE PESOS Y SESGOS (Gradient Descent)
        # --------------------------------------------------
        # Actualizar Capa Oculta -> Salida
        for i in range(2):
            self.w_ho[i] += self.tasa_aprendizaje * gradiente_salida * oculta[i]
        self.b_o += self.tasa_aprendizaje * gradiente_salida
        
        # Actualizar Capa Entrada -> Oculta
        for i in range(2):
            for j in range(2):
                self.w_ih[j][i] += self.tasa_aprendizaje * gradientes_oculta[i] * entrada[j]
            self.b_h[i] += self.tasa_aprendizaje * gradientes_oculta[i]
            
        # Retornamos el error cuadrático medio de este ejemplo
        return error_salida ** 2

    def predecir(self, entrada):
        # Repite el Forward Pass para dar un resultado final
        oculta = [0.0, 0.0]
        for i in range(2):
            suma = self.b_h[i]
            for j in range(2):
                suma += entrada[j] * self.w_ih[j][i]
            oculta[i] = self.funcion_activacion(suma)
            
        suma_salida = self.b_o
        for i in range(2):
            suma_salida += oculta[i] * self.w_ho[i]
            
        return self.funcion_activacion(suma_salida)

# ==========================================
# FLUJO PRINCIPAL
# ==========================================
if __name__ == "__main__":
    mostrar_cabecera()
    time.sleep(1)

    # Datos de entrenamiento: Compuerta lógica XOR
    datos_x = [[0, 0], [0, 1], [1, 0], [1, 1]]
    datos_y = [0, 1, 1, 0]
    
    red = RedNeuronalSimple()
    epocas = 10000

    print("[INFO] Iniciando entrenamiento de la red...")
    print("-" * 50)
    
    # Bucle de Entrenamiento
    for epoca in range(epocas):
        error_total = 0.0
        for i in range(len(datos_x)):
            error_total += red.entrenar(datos_x[i], datos_y[i])
            
        # Imprimir progreso cada 2000 épocas
        if epoca % 2000 == 0 or epoca == epocas - 1:
            print(f"Época {epoca:05d} | Error (Loss): {error_total/len(datos_x):.6f}")
            time.sleep(0.2) # Pequeña pausa para efecto visual en consola

    print("-" * 50)
    print("[INFO] Entrenamiento completado con éxito.\n")
    
    print("[INFO] Fase de Inferencia (Prueba):")
    print("Entrada   | Predicción Cruda | Clasificación | Esperado")
    print("-" * 55)
    
    # Bucle de Prueba
    for i in range(len(datos_x)):
        prediccion = red.predecir(datos_x[i])
        # Clasificamos como 1 si pasa de 0.5, sino 0
        clasificacion = 1 if prediccion >= 0.5 else 0
        estado = "[OK]" if clasificacion == datos_y[i] else "[FAIL]"
        
        print(f"{datos_x[i]} | {prediccion:.6f}         |       {clasificacion}       |    {datos_y[i]}    {estado}")
    
    print("\n========================================================")