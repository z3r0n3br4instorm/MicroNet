#include "nn.h"
#include <Arduino.h>

NeuralNetwork::NeuralNetwork(int input, int hidden_layers, int hidden_nodes, int output) 
    : input_nodes(input), hidden_layers(hidden_layers), hidden_nodes_per_layer(hidden_nodes), output_nodes(output) {
    Serial.println("Neural Network initialized with:");
    Serial.print(input_nodes);
    Serial.print(" input nodes, ");
    Serial.print(hidden_layers);
    Serial.print(" hidden layers with ");
    Serial.print(hidden_nodes_per_layer);
    Serial.print(" nodes each, and ");
    Serial.print(output_nodes);
    Serial.println(" output nodes.");
}

void NeuralNetwork::displayNetworkInfo() {
    Serial.print("Input Nodes: ");
    Serial.println(input_nodes);
    Serial.print("Hidden Layers: ");
    Serial.println(hidden_layers);
    Serial.print("Nodes per Hidden Layer: ");
    Serial.println(hidden_nodes_per_layer);
    Serial.print("Output Nodes: ");
    Serial.println(output_nodes);
}

void NeuralNetwork::build_nn() {
    // Initialize weight matrices and bias for input layers
    input_layer_weights = VectorXf::Random(input_nodes);
    input_layer_bias = VectorXf::Random(input_nodes);
    input_layer_nodes = VectorXf::Random(input_nodes);
    gradient_matrix = MatrixXf::Random(output_nodes, output_nodes);

    for (int i = 0; i < hidden_layers; i++) {
        if (i == 0) { 
            weights.push_back(MatrixXf::Random(hidden_nodes_per_layer, input_nodes)); 
            bias.push_back(VectorXf::Random(hidden_nodes_per_layer));  
            hidden_nodes.push_back(VectorXf::Random(hidden_nodes_per_layer));
        } else {
            weights.push_back(MatrixXf::Random(hidden_nodes_per_layer, hidden_nodes_per_layer));
            bias.push_back(VectorXf::Random(hidden_nodes_per_layer));
            hidden_nodes.push_back(VectorXf::Random(hidden_nodes_per_layer));
        }
    }

    // Initialize weight matrix and bias for output layer
    output_layer_weights = MatrixXf::Random(output_nodes, hidden_nodes_per_layer);
    output_layer_nodes = VectorXf::Random(output_nodes);
    output_layer_bias = VectorXf::Random(output_nodes);

    Serial.println("Neural Network built successfully!");
}

float NeuralNetwork::sigmoid_activation(float x) {
    return (1.0f / (1.0f + exp(-x)));
}

float NeuralNetwork::derivative_sigmoid_scalaer(float y) {
    return (y * (1.0f - y));
}

VectorXf NeuralNetwork::apply_sigmoid(const VectorXf& vec) {
    VectorXf result(vec.size());
    for (int i = 0; i < vec.size(); i++) {
        result(i) = sigmoid_activation(vec(i));
    }
    return result;
}

VectorXf NeuralNetwork::derivative_sigmoid(const VectorXf& vec) {
    VectorXf result(vec.size());
    for (int i = 0; i < vec.size(); i++) {
        result(i) = derivative_sigmoid_scalaer(vec(i));
    }
    return result;
}

VectorXf NeuralNetwork::feedForward(const VectorXf& input) {
    // Getting output from input layer
    if (input.size() != input_nodes) {
        Serial.println("Input size does not match the number of input nodes.");
        return VectorXf::Zero(output_nodes);
    }
    original_input = input;
    current_layer = input;

    // Getting output from hidden layers
    for (int i = 0; i < hidden_layers; i++) {
        hidden_nodes[i] = weights[i] * current_layer + bias[i];
        hidden_nodes[i] = apply_sigmoid(hidden_nodes[i]);
        current_layer = hidden_nodes[i];
    }

    output_layer_nodes = output_layer_weights * current_layer + output_layer_bias;
    output_layer_nodes = apply_sigmoid(output_layer_nodes);
    
    return output_layer_nodes;
}

void NeuralNetwork::reinforced_train(float learning_rate, float reward, const VectorXf& action_taken) {
    float effective_rate = learning_rate * reward;
    VectorXf output_gradients = derivative_sigmoid(output_layer_nodes);
    VectorXf policy_gradients = output_gradients.cwiseProduct(action_taken) * effective_rate;
    
    // Update output layer weights
    MatrixXf output_weight_deltas = policy_gradients * hidden_nodes[hidden_layers-1].transpose();
    output_layer_weights += output_weight_deltas;
    output_layer_bias += policy_gradients;
    
    // Propagate the gradients backward through the network
    VectorXf next_layer_gradients = policy_gradients;
    
    for (int i = hidden_layers - 1; i >= 0; i--) {
        VectorXf hidden_gradients;
        if (i == hidden_layers - 1) {
            hidden_gradients = output_layer_weights.transpose() * next_layer_gradients;
        } else {
            hidden_gradients = weights[i + 1].transpose() * next_layer_gradients;
        }
        
        VectorXf hidden_derivatives = derivative_sigmoid(hidden_nodes[i]);
        hidden_gradients = hidden_gradients.cwiseProduct(hidden_derivatives) * effective_rate;
        VectorXf input_to_this_layer = (i == 0) ? original_input : hidden_nodes[i-1];
        
        // Update weights and biases
        MatrixXf weight_delta = hidden_gradients * input_to_this_layer.transpose();
        weights[i] += weight_delta;
        bias[i] += hidden_gradients;
        
        // Pass gradients to next iteration
        next_layer_gradients = hidden_gradients;
    }
}

VectorXf NeuralNetwork::softmax(const VectorXf& vec) {
    VectorXf result(vec.size());
    float max_val = vec.maxCoeff();
    float sum = 0.0f;
    
    for (int i = 0; i < vec.size(); i++) {
        result(i) = exp(vec(i) - max_val);
        sum += result(i);
    }
    
    for (int i = 0; i < vec.size(); i++) {
        result(i) /= sum;
    }
    
    return result;
}

void NeuralNetwork::normalized_reinforced_train(float learning_rate, float reward, const VectorXf& action_taken) {
    float effective_rate = learning_rate * reward;
    
    VectorXf normalized_outputs = softmax(output_layer_nodes);
    VectorXf policy_gradients = (action_taken - normalized_outputs) * effective_rate;
    
    MatrixXf output_weight_deltas = policy_gradients * hidden_nodes[hidden_layers-1].transpose();
    output_layer_weights += output_weight_deltas;
    output_layer_bias += policy_gradients;
    
    // Propagate the gradients backward through the network
    VectorXf next_layer_gradients = policy_gradients;
    
    for (int i = hidden_layers - 1; i >= 0; i--) {
        VectorXf hidden_gradients;
        if (i == hidden_layers - 1) {
            hidden_gradients = output_layer_weights.transpose() * next_layer_gradients;
        } else {
            hidden_gradients = weights[i + 1].transpose() * next_layer_gradients;
        }
        
        VectorXf hidden_derivatives = derivative_sigmoid(hidden_nodes[i]);
        hidden_gradients = hidden_gradients.cwiseProduct(hidden_derivatives) * effective_rate;
        VectorXf input_to_this_layer = (i == 0) ? original_input : hidden_nodes[i-1];
        
        // Update weights and biases
        MatrixXf weight_delta = hidden_gradients * input_to_this_layer.transpose();
        weights[i] += weight_delta;
        bias[i] += hidden_gradients;
        
        // Pass gradients to next iteration
        next_layer_gradients = hidden_gradients;
    }
}

void NeuralNetwork::train(float learning_rate, VectorXf& control) {
    // Update output layer weights
    VectorXf outputErrors = control - output_layer_nodes;
    VectorXf actual_outputs = derivative_sigmoid(output_layer_nodes);
    VectorXf gradients = outputErrors.cwiseProduct(actual_outputs) * learning_rate;
    MatrixXf weight_deltas = gradients * hidden_nodes[hidden_layers-1].transpose();
    output_layer_weights += weight_deltas;
    
    VectorXf next_layer_errors = outputErrors;

    for (int i = hidden_layers - 1; i >= 0; i--) {
        VectorXf hidden_errors;
        if (i == hidden_layers - 1) {
            hidden_errors = output_layer_weights.transpose() * next_layer_errors;
        } else {
            hidden_errors = weights[i + 1].transpose() * next_layer_errors;
        }
        VectorXf hidden_derivatives = derivative_sigmoid(hidden_nodes[i]);
        VectorXf hidden_gradients = hidden_errors.cwiseProduct(hidden_derivatives) * learning_rate;

        VectorXf input_to_this_layer = (i == 0) ? original_input : hidden_nodes[i-1];
        MatrixXf weight_delta = hidden_gradients * input_to_this_layer.transpose();
        weights[i] += weight_delta;

        bias[i] += hidden_gradients;
        next_layer_errors = hidden_errors;
    }
}

void NeuralNetwork::initWeightStorage() {
    if (!SPIFFS.begin(true)) {
        Serial.println("SPIFFS Mount Failed. Weights will not be persistent.");
        return;
    }
    Serial.println("SPIFFS mounted successfully for weight storage.");
}

bool NeuralNetwork::saveWeights(const char* filename) {
    File file = SPIFFS.open(filename, FILE_WRITE);
    if (!file) {
        Serial.println("Failed to open file for writing");
        return false;
    }
    
    // Save dimensions first
    file.write((uint8_t*)&input_nodes, sizeof(input_nodes));
    file.write((uint8_t*)&hidden_layers, sizeof(hidden_layers));
    file.write((uint8_t*)&hidden_nodes_per_layer, sizeof(hidden_nodes_per_layer));
    file.write((uint8_t*)&output_nodes, sizeof(output_nodes));
    
    // Save input layer weights and bias
    for (int i = 0; i < input_nodes; i++) {
        float val = input_layer_weights(i);
        file.write((uint8_t*)&val, sizeof(float));
    }
    
    for (int i = 0; i < input_nodes; i++) {
        float val = input_layer_bias(i);
        file.write((uint8_t*)&val, sizeof(float));
    }
    
    // Save hidden layer weights and biases
    for (int layer = 0; layer < hidden_layers; layer++) {
        // Save weights for this layer
        int rows = weights[layer].rows();
        int cols = weights[layer].cols();
        
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                float val = weights[layer](i, j);
                file.write((uint8_t*)&val, sizeof(float));
            }
        }
        
        // Save biases for this layer
        for (int i = 0; i < bias[layer].size(); i++) {
            float val = bias[layer](i);
            file.write((uint8_t*)&val, sizeof(float));
        }
    }
    
    // Save output layer weights and bias
    for (int i = 0; i < output_nodes; i++) {
        for (int j = 0; j < hidden_nodes_per_layer; j++) {
            float val = output_layer_weights(i, j);
            file.write((uint8_t*)&val, sizeof(float));
        }
    }
    
    for (int i = 0; i < output_nodes; i++) {
        float val = output_layer_bias(i);
        file.write((uint8_t*)&val, sizeof(float));
    }
    
    file.close();
    Serial.println("Neural network weights saved successfully!");
    return true;
}

bool NeuralNetwork::loadWeights(const char* filename) {
    if (!SPIFFS.exists(filename)) {
        Serial.println("Weights file not found. Will use random weights.");
        return false;
    }
    
    File file = SPIFFS.open(filename, FILE_READ);
    if (!file) {
        Serial.println("Failed to open weights file for reading");
        return false;
    }
    
    // Read dimensions
    int in_nodes, h_layers, h_nodes, out_nodes;
    file.read((uint8_t*)&in_nodes, sizeof(in_nodes));
    file.read((uint8_t*)&h_layers, sizeof(h_layers));
    file.read((uint8_t*)&h_nodes, sizeof(h_nodes));
    file.read((uint8_t*)&out_nodes, sizeof(out_nodes));
    
    // Verify dimensions match
    if (in_nodes != input_nodes || h_layers != hidden_layers || 
        h_nodes != hidden_nodes_per_layer || out_nodes != output_nodes) {
        Serial.println("Network architecture in file doesn't match current network");
        file.close();
        return false;
    }
    
    // Initialize vectors and matrices with proper sizes before loading
    input_layer_weights = VectorXf::Zero(input_nodes);
    input_layer_bias = VectorXf::Zero(input_nodes);
    input_layer_nodes = VectorXf::Zero(input_nodes);
    gradient_matrix = MatrixXf::Zero(output_nodes, output_nodes);
    
    // Clear any existing weights and biases
    weights.clear();
    bias.clear();
    hidden_nodes.clear();
    
    // Initialize the arrays with proper dimensions
    for (int i = 0; i < hidden_layers; i++) {
        if (i == 0) {
            weights.push_back(MatrixXf::Zero(hidden_nodes_per_layer, input_nodes));
        } else {
            weights.push_back(MatrixXf::Zero(hidden_nodes_per_layer, hidden_nodes_per_layer));
        }
        bias.push_back(VectorXf::Zero(hidden_nodes_per_layer));
        hidden_nodes.push_back(VectorXf::Zero(hidden_nodes_per_layer));
    }
    
    output_layer_weights = MatrixXf::Zero(output_nodes, hidden_nodes_per_layer);
    output_layer_nodes = VectorXf::Zero(output_nodes);
    output_layer_bias = VectorXf::Zero(output_nodes);
    
    // Load input layer weights and bias
    for (int i = 0; i < input_nodes; i++) {
        float val;
        file.read((uint8_t*)&val, sizeof(float));
        input_layer_weights(i) = val;
    }
    
    for (int i = 0; i < input_nodes; i++) {
        float val;
        file.read((uint8_t*)&val, sizeof(float));
        input_layer_bias(i) = val;
    }
    
    // Load hidden layer weights and biases
    for (int layer = 0; layer < hidden_layers; layer++) {
        // Load weights for this layer
        int rows = weights[layer].rows();
        int cols = weights[layer].cols();
        
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                float val;
                file.read((uint8_t*)&val, sizeof(float));
                weights[layer](i, j) = val;
            }
        }
        
        // Load biases for this layer
        for (int i = 0; i < bias[layer].size(); i++) {
            float val;
            file.read((uint8_t*)&val, sizeof(float));
            bias[layer](i) = val;
        }
    }
    
    // Load output layer weights and bias
    for (int i = 0; i < output_nodes; i++) {
        for (int j = 0; j < hidden_nodes_per_layer; j++) {
            float val;
            file.read((uint8_t*)&val, sizeof(float));
            output_layer_weights(i, j) = val;
        }
    }
    
    for (int i = 0; i < output_nodes; i++) {
        float val;
        file.read((uint8_t*)&val, sizeof(float));
        output_layer_bias(i) = val;
    }
    
    file.close();
    Serial.println("Neural network weights loaded successfully!");
    return true;
}
