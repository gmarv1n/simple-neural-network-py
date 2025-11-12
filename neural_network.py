import numpy as np
"""
ПРОСТАЯ НЕЙРОННАЯ СЕТЬ ДЛЯ ЗАДАЧИ XOR

Что это:
- Реализация простой нейросети с нуля на Python
- Решает задачу XOR (исключающее ИЛИ) - классическую проблему, которую невозможно решить линейными методами
- Сеть имеет архитектуру: 2 входных нейрона → 8 скрытых нейронов → 1 выходной нейрон

Зачем это:
- Понять как работают нейросети изнутри
- Увидеть прямой и обратный проход (forward/backward propagation)
- Научиться настраивать веса через градиентный спуск

Как работает:
1. Прямой проход: данные проходят через сеть, получаются предсказания
2. Вычисление ошибки: сравниваем предсказания с правильными ответами
3. Обратный проход: вычисляем градиенты и обновляем веса
4. Повторяем тысячи раз пока сеть не научится

XOR table
input_1 input_2 result
0       0       0
0       1       1
1       0       1
1       1       0
Грубо: нужно чтобы значения инпутов отличались
"""

class SimpleNeuralNetwork:
    def __init__(self, input_size=2, hidden_size=8, output_size=1):
        # размеры слоев
        self.input_size = input_size # 2 нейрона - входные параметры
        self.hidden_size = hidden_size # 8 нейронов - правила для принятия решений
        self.output_size = output_size # 1 нейрон - итоговый приниматель решения, который слушает скрытых 8
        
        # Инициализация весов
        # веса между входным и скрытым слоем
        # weights_input_to_hidden - то насколько каждый входной параметры важен для каждого из 8 скрытых нейронов
        # это типа "правила"
        # [[-3.57687312e-01  7.64809936e-01  3.39545645e-01 -1.13020455e+00
        # -2.75064192e-01 -5.61325466e-02  5.07592732e-01  1.59440214e-01]
        # [ 6.84737482e-04  1.63749092e-01 -1.24519463e+00  4.81636335e-02
        # 9.71208711e-01  1.90832986e-01 -3.79206025e-02  6.68914547e-01]]
        self.weights_input_to_hidden = np.random.randn(self.input_size, self.hidden_size) * 0.5
        # bias_hidden - [[0. 0. 0. 0. 0. 0. 0. 0.]] - это смещения для скрытого слоя
        # позволяющие срабатывать нейронам при разных порогах. Изменяются при обучении
        self.bias_hidden = np.zeros((1, self.hidden_size)) * 0.1
        
        # веса между скрытым и выходным слоем
        # weights_hidden_to_output - то насколько активация каждого скрытого нерона (правила) важна для принятия итогового решения
        # [[ 0.55418647]
        # [ 0.45222591]
        # [-0.32345043]
        # [ 0.64357664]
        # [-0.27667661]
        # [-0.61666258]
        # [-0.27111859]
        # [-0.55910064]]
        self.weights_hidden_to_output = np.random.randn(self.hidden_size, self.output_size) * 0.5
        # bias_output - [[0.]] - это смещение для выходного нейрона, изменяется при обучении
        self.bias_output = np.zeros((1, self.output_size)) * 0.1
        

        print(f"Net created: {input_size}-{hidden_size}-{output_size}")
        print("Архитектура: вход → скрытый слой → выход")
    
    def forward(self, input_data): 
        """
        Прямой проход - передача данных от входа к выходу через все слои
        """
        # Проход от входа к скрытому слою
        # перемножает входные параметры input_data на матрицу weights_input_to_hidden и складывает со смещением (все это для правил)
        self.hidden_layer_input = np.dot(input_data, self.weights_input_to_hidden) + self.bias_hidden
        # получение результат - насколько в итоге входные результаты соответствуют каждому правилу
        self.hidden_layer_output = self.sigmoid(self.hidden_layer_input)
        
        # Проход от скрытого слоя к выходу
        # то же самое что и с z2, но уже относительно того насколько каждый результат из правил важен для принятия окончательного решения
        self.output_layer_input = np.dot(self.hidden_layer_output, self.weights_hidden_to_output) + self.bias_output
        self.output_layer_output = self.sigmoid(self.output_layer_input)
        
        return self.output_layer_output
        
    def sigmoid(self, x):
        """
        Функция активации
        Преобразует любой число в диапазон от 0 до 1
        """
        return 1 / (1 + np.exp(-x))
    
    def backward(self, input_data, target_output, learning_rate=0.1):
        """
        Обратный проход (backpropaganation) обучение сети через градиентный спуск
        
        Принцип работы:
            1. Вычисляем насколько мы ошиблись (разница предсказание-ответ)
            2. Распространяем ошибку ОБРАТНО от выхода ко входу
            3. Вычисляем градиенты - направления для изменения весов
            4. Обновляем веса в сторону уменьшения ошибки
    
        Обратное распространение ошибки
        input_data - входные данные
        target_output - правильные ответы
        learning_rate - скорость обучения
        """
        num_examples = input_data.shape[0] # количество примеров (кол-во строк в матрице)
        
        # прямой проход делаем чтобы получить текущие предсказания
        self.forward(input_data)
        
        # Вычисляем ошибку на выходе - вычисляем разницу между предсказаниями и правильными ответами
        # положительная - переоценили, отрицательная - недооценили
        self.error = self.output_layer_output - target_output
        
        # Градиенты для выходного слоя
        # output_gradient - насколько и в каком направлении нужно изменить входной сигнал
        output_gradient = self.error * self.sigmoid_derivative(self.output_layer_output)
        # gradient_weights_hidden_to_output - как нужно изменить веса между скрытым и входным слоем
        gradient_weights_hidden_to_output = np.dot(self.hidden_layer_output.T, output_gradient) / num_examples
        # gradient_bias_output - как нужно изменить смещение выходного нейрона
        gradient_bias_output = np.sum(output_gradient, axis=0, keepdims=True) / num_examples
        
        # Градиенты для скрытого слоя
        # hidden_gradient - ошибка, дошедшая до скрытого слоя, поулчаем насколько каждый нейрон виноват в ошибке
        hidden_gradient = np.dot(output_gradient, self.weights_hidden_to_output.T) * self.sigmoid_derivative(self.hidden_layer_output)
        # gradient_weights_input_to_hidden - насколько нужно изменить каждый весь от входов к скрытым нейронам
        gradient_weights_input_to_hidden = np.dot(input_data.T, hidden_gradient) / num_examples
        # gradient_bias_hidden - насколько нужно изменить смещения для порогов срабатывания скрытых нейронов
        gradient_bias_hidden = np.sum(hidden_gradient, axis=0, keepdims=True) / num_examples
        
        # Обновляем веса между скрытым и выходные
        self.weights_hidden_to_output -= learning_rate * gradient_weights_hidden_to_output
        self.bias_output -= learning_rate * gradient_bias_output
        
        # Обновляем веса между входным и скрытым
        self.weights_input_to_hidden -= learning_rate * gradient_weights_input_to_hidden
        self.bias_hidden -= learning_rate * gradient_bias_hidden
                
    def sigmoid_derivative(self, x):
        """ 
        Производная сигмоиды 
        Показывает как быстро меняется сигмоида в каждой точке
        """
        return x * (1 - x)
    
    def compute_loss(self, target_output):
        """
        Вычисление среднеквадратичной ошибки
        Чем меньше значение - тем лучше предсказания
        """
        return np.mean((self.output_layer_output - target_output) ** 2)
    

if __name__ == "__main__":
    # данные XOR
    # тренировочные примеры training_inputs - примеры, expected_outputs - правильные ответы
    training_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    expected_outputs = np.array([[0], [1], [1], [0]])

    # создаем сеть
    neural_network = SimpleNeuralNetwork()

    # трениурем
    # Процесс обучения - многократно повторяем прямой и обратный проходы
    training_epochs = 100000
    for epoch in range(training_epochs): 
        # прямой проход: получаем предсказания
        neural_network.forward(training_inputs)
        
        # вычисляем текущую ощибку
        loss = neural_network.compute_loss(expected_outputs)

        # обратный проход: обучаем сеть (получаем и вносим исправления в веса и смещения)
        neural_network.backward(training_inputs, expected_outputs, learning_rate=1.0)
        
        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}")
            
    print("\n"+"="*50)
    print("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ:")
    print("\n"+"="*50)
    # Тестируем
    predictions = neural_network.forward(training_inputs)
    for i in range(len(training_inputs)):
        input_val = training_inputs[i]
        prediction = predictions[i][0]
        target = expected_outputs[i][0]
        
        binary_prediction = 1 if prediction > 0.5 else 0
        status = "✓" if binary_prediction == target else "✗"
        
        print(f"{status} Вход: {input_val}, Предсказание: {prediction:.4f} → {binary_prediction}, Ожилалось: {target}")
        
    print(f"Обучение завершено за {training_epochs} эпох")