#ifndef NN_H
#define NN_H

#include <ArduinoEigenDense.h>
#include <vector>
#include <SPIFFS.h>

using namespace Eigen;

class NeuralNetwork {
    public:
        int input_nodes;
        int hidden_layers;
        int hidden_nodes_per_layer;
        int output_nodes;
        VectorXf input_layer_weights;
        VectorXf input_layer_bias;
        VectorXf input_layer_nodes;
        std::vector<MatrixXf> weights;
        std::vector<VectorXf> bias;
        std::vector<VectorXf> hidden_nodes;
        MatrixXf output_layer_weights;
        MatrixXf gradient_matrix;
        VectorXf output_layer_nodes;
        VectorXf output_layer_bias;
        VectorXf current_layer;
        VectorXf original_input;

        NeuralNetwork(int input, int hidden_layers, int hidden_nodes, int output);
        void displayNetworkInfo();
        void build_nn();
        float sigmoid_activation(float x);
        float derivative_sigmoid_scalaer(float y);
        VectorXf apply_sigmoid(const VectorXf& vec);
        VectorXf derivative_sigmoid(const VectorXf& vec);
        VectorXf softmax(const VectorXf& vec);
        VectorXf feedForward(const VectorXf& input);
        void reinforced_train(float learning_rate, float reward, const VectorXf& action_taken);
        void train(float learning_rate, VectorXf& control);
        void normalized_reinforced_train(float learning_rate, float reward, const VectorXf& action_taken);
        
        // Weight persistence methods
        bool saveWeights(const char* filename);
        bool loadWeights(const char* filename);
        void initWeightStorage();
};

#endif // NN_H
