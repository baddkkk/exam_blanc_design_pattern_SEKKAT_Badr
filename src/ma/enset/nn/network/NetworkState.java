package ma.enset.nn.network;

/**
 * PATTERN STATE : interface des états du réseau. Chaque état définit le comportement de
 * fit/train/predict ; les transitions sont décidées par les états eux-mêmes.
 */
public interface NetworkState {
    String name();
    void fit(NeuralNetwork nn);
    void train(NeuralNetwork nn, double[][] inputs, double[][] targets, int epochs, double lr);
    double[] predict(NeuralNetwork nn, double[] input);
}
