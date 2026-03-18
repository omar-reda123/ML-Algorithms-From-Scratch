import random
import math
import numpy as np


class NeuralNetwork:
    def __init__(self, hidden_layer_weights, output_layer_weights, activation_type = 'poly'):
        self.lr = 0.5  # learning rate
        self.hidden_layer = NeuronLayer(hidden_layer_weights, activation_type)
        self.output_layer = NeuronLayer(output_layer_weights, activation_type)

    def feed_forward(self, input):
        hidden_layer_output=self.hidden_layer.feed_forward(np.array(input))
        output_layer_output=self.output_layer.feed_forward(hidden_layer_output)
        return output_layer_output

    def compute_delta(self, target):
        # Base case rule for output layer
        self.dE_dO_net = np.zeros(len(self.output_layer.neurons)) #initialization for delta
        for o, o_node in enumerate(self.output_layer.neurons): #idx_output_node,output_node
            dE_dO_out= o_node.output - target[o] #output-target
            d_out_d_net=o_node.activation_derv() #activation derivative
            self.dE_dO_net[o]=dE_dO_out * d_out_d_net
            #print(f'Delta o[{o}]: {self.dE_dO_net[o]}')

        # Sum on neighbours formula for hidden neuron
        self.dE_dH_net = np.zeros(len(self.hidden_layer.neurons)) #initialization for delta
        for h, h_node in enumerate(self.hidden_layer.neurons): #idx_hidden_node,hidden_node
            dE_dH_out=0
            for o, to_node in enumerate(self.output_layer.neurons): #idx_next_output_node,next_output_node
                dO_net_dH_out=to_node.weights[h] #output of the hidden edge, input of output edge
                dE_dH_out+= dO_net_dH_out * self.dE_dO_net[o]
            d_out_d_net=h_node.activation_derv() #activation derivative
            self.dE_dH_net[h]=dE_dH_out*d_out_d_net
            #print(f'Delta h[{h}]: {self.dE_dH_net[h]}')


    def update_weights(self):
        # Update output layer
        # dE_dW=dE_dO_net * dO_net_dw(h)
        for o, o_node in enumerate(self.output_layer.neurons):
            for h in range(len(o_node.weights)):
                dE_dW = self.dE_dO_net[o] * o_node.input[h]
                o_node.weights[h] -= dE_dW * self.lr # gradient descent equation
                #print(f'node o: {o} - w_ho: {h}: Delata {dE_dW} => new w = {o_node.weights[h]}')


        # Update hidden layer
        # dE_dW=dE_dH_net * dH_net_dw(x) 
        for h, h_node in enumerate(self.hidden_layer.neurons):
            for x in range(len(h_node.weights)):
                dE_dW = self.dE_dH_net[h] * h_node.input[x]
                h_node.weights[x] -= dE_dW * self.lr # gradient descent equation
                #print(f'node h: {h} - w_ih: {x}: Delata {dE_dW} => new w = {h_node.weights[x]}')
        
    def train_step(self, input, target):
        output = self.feed_forward(input)
        #print('network output:', output)
        self.compute_delta(target)
        self.update_weights()


class NeuronLayer:
    def __init__(self, weights, activation_type):
        # Consist of list of Neuron
        #weights matrix is n*m where n (weights.shape[0]) is the number of neurons in the layer, and m (weights.shape[1]) is the number of inputs to this layer or number of weights per neuron 
        num_neurons_per_layer=weights.shape[0]
        self.neurons= []

        for neuron_idx in range(num_neurons_per_layer):
                self.neurons.append(Neuron(weights[neuron_idx],activation_type))
        

    def feed_forward(self, inputs):
        outputs = []
        array_inputs=np.array(inputs)
        for neuron in self.neurons:
            out_neuron=neuron.calc_net_out(array_inputs)
            outputs.append(out_neuron)

        return np.array(outputs)


class Neuron:
    def __init__(self, weights, activation_type):
        self.weights = weights #1d array
        self.activation_type = activation_type

    def calc_net_out(self, input):
        self.input=input #Xs (1d array)
        self.net=np.dot(self.input,self.weights)#Xs * Ws
        self.output=self.activation(self.net) #f(net)
        return self.output

    def activation(self, net):
        if self.activation_type=="poly":
            return net ** 2
        
        if self.activation_type=="sigmoid":
            return 1 / (1 + math.exp(-net))
        return net #identity

    def activation_derv(self):
        if self.activation_type=="poly":
            return 2* self.net 
        
        if self.activation_type=="sigmoid":
            return self.output * (1 - self.output)
        return 1 #identity
        





def poly():     # 2 x 2 x 2
    hidden_layer_weights = np.array([[1, 1],
                                     [2, 1]])
    output_layer_weights = np.array([[2, 1],
                                     [1, 0]])

    nn = NeuralNetwork(hidden_layer_weights, output_layer_weights, 'poly')

    nn.train_step([1, 1], [290, 14])

    '''
    network output: [289, 16]
    Delta o[0]: -34.0
    Delta o[1]: 16.0
    Delta h[0]: -208.0
    Delta h[1]: -204.0
    node o: 0 - w_ho: 0: Delata -136.0 => new w = 70.0
    node o: 0 - w_ho: 1: Delata -306.0 => new w = 154.0
    node o: 1 - w_ho: 0: Delata 64.0 => new w = -31.0
    node o: 1 - w_ho: 1: Delata 144.0 => new w = -72.0
    node h: 0 - w_ih: 0: Delata -208.0 => new w = 105.0
    node h: 0 - w_ih: 1: Delata -208.0 => new w = 105.0
    node h: 1 - w_ih: 0: Delata -204.0 => new w = 104.0
    node h: 1 - w_ih: 1: Delata -204.0 => new w = 103.0
    '''


def sigm():     # 2 4 3
    hidden_layer_weights = np.array([[0.1, 0.1],      # 4x2 NOT 2x4
                                     [0.2, 0.1],
                                     [0.1, 0.3],
                                     [0.5, 0.01]])

    output_layer_weights = np.array([[0.1, 0.2, 0.1, 0.2],
                                     [0.1, 0.1, 0.1, 0.5],
                                     [0.1, 0.4, 0.3, 0.2]])

    nn = NeuralNetwork(hidden_layer_weights, output_layer_weights, 'sigmoid')

    nn.train_step([1, 2], [0.4, 0.7, 0.6])

    '''
    network output: [0.5913212667539777, 0.6219200057374265, 0.6508562785102494]
    Delta o[0]: 0.04623477887224621
    Delta o[1]: -0.01835937944358026
    Delta o[2]: 0.011556701931083076
    Delta h[0]: 0.000963950492482261
    Delta h[1]: 0.0028912254002713203
    Delta h[2]: 0.001386714367431997
    Delta h[3]: 0.000556197739142091
    node o: 0 - w_ho: 0: Delata 0.026559222739603632 => new w = 0.0867203886301982
    node o: 0 - w_ho: 1: Delata 0.027680191578841717 => new w = 0.18615990421057915
    node o: 0 - w_ho: 2: Delata 0.030893513891333994 => new w = 0.08455324305433301
    node o: 0 - w_ho: 3: Delata 0.028996038295713737 => new w = 0.18550198085214314
    node o: 1 - w_ho: 0: Delata -0.010546408134670482 => new w = 0.10527320406733524
    node o: 1 - w_ho: 1: Delata -0.010991533920193718 => new w = 0.10549576696009687
    node o: 1 - w_ho: 2: Delata -0.01226751284879592 => new w = 0.10613375642439797
    node o: 1 - w_ho: 3: Delata -0.01151404380893776 => new w = 0.5057570219044689
    node o: 2 - w_ho: 0: Delata 0.006638660943333523 => new w = 0.09668066952833325
    node o: 2 - w_ho: 1: Delata 0.006918854837737182 => new w = 0.39654057258113146
    node o: 2 - w_ho: 2: Delata 0.007722046916941944 => new w = 0.29613897654152904
    node o: 2 - w_ho: 3: Delata 0.007247759802026145 => new w = 0.19637612009898694
    node h: 0 - w_ih: 0: Delata 0.000963950492482261 => new w = 0.09951802475375887
    node h: 0 - w_ih: 1: Delata 0.001927900984964522 => new w = 0.09903604950751775
    node h: 1 - w_ih: 0: Delata 0.0028912254002713203 => new w = 0.19855438729986435
    node h: 1 - w_ih: 1: Delata 0.005782450800542641 => new w = 0.09710877459972869
    node h: 2 - w_ih: 0: Delata 0.001386714367431997 => new w = 0.09930664281628401
    node h: 2 - w_ih: 1: Delata 0.002773428734863994 => new w = 0.298613285632568
    node h: 3 - w_ih: 0: Delata 0.000556197739142091 => new w = 0.49972190113042897
    node h: 3 - w_ih: 1: Delata 0.001112395478284182 => new w = 0.00944380226085791
    '''

def train_xor():
    print("--- Training XOR Problem ---")
    
    # 1. الداتا (Inputs)
    # (0,0) -> 0
    # (0,1) -> 1
    # (1,0) -> 1
    # (1,1) -> 0
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    Y = [[0], [1], [1], [0]] # Target لازم يكون ليست عشان الكود بتاعك بيعمل indexing

    # 2. الأوزان العشوائية (Initialization)
    # بنستخدم random عشان نكسر الـ Symmetry (مهم جداً في التدريب الحقيقي)
    np.random.seed(42) # عشان النتائج تطلع هي هي كل مرة
    
    # Hidden Layer: 4 Neurons instead of 2
    w_hidden = np.random.uniform(low=-1, high=1, size=(4, 2)) 
    
    # Output Layer: receives 4 inputs now
    w_output = np.random.uniform(low=-1, high=1, size=(1, 4))
    
    # 3. إنشاء الشبكة (Sigmoid is a MUST for XOR)
    nn = NeuralNetwork(w_hidden, w_output, 'sigmoid')

    # 4. حلقة التدريب (Training Loop)
    epochs = 20000
    for i in range(epochs):
        # بنختار عينة عشوائية من الـ 4 (Stochastic Gradient Descent)
        idx = np.random.randint(0, 4)
        input_data = X[idx]
        target_data = Y[idx]
        
        # خطوة تدريب (هنا لازم تكون لاغي الـ print من الكلاس)
        nn.train_step(input_data, target_data)
        
        # كل 1000 مرة اطبعلنا وصلنا لفين
        if i % 5000 == 0:
            print(f"Epoch {i}: Training...")

    # 5. الاختبار (Testing)
    print("\n--- Final Results ---")
    for i in range(4):
        pred = nn.feed_forward(X[i])
        print(f"Input: {X[i]} -> Prediction: {pred[0]:.4f} (Target: {Y[i][0]})")

if __name__ == '__main__':
    #poly()
    #sigm()
    train_xor()

